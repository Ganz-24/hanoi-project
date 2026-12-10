"""Sequential execution with an audit log and no automatic recovery after faults."""

import time
from dataclasses import asdict
from typing import Callable, Protocol

from .config import Configuration, Pose
from .model import Board
from .planner import Plan


class Backend(Protocol):
    def get_pose(self) -> Pose: ...
    def move_to(self, pose: Pose) -> None: ...
    def set_gripper(self, target: float, accepted: tuple[float, float], simulated: float) -> float: ...
    def stop(self) -> None: ...


class DryRunBackend:
    """Command simulator. It does not simulate contact, dynamics or arm kinematics."""

    def __init__(self, config: Configuration):
        self.pose = config.start_pose
        self.stopped = False
        self.action_count = 0

    def get_pose(self) -> Pose:
        return self.pose

    def move_to(self, pose: Pose) -> None:
        self.action_count += 1
        self.pose = pose

    def set_gripper(self, target: float, accepted: tuple[float, float], simulated: float) -> float:
        self.action_count += 1
        return simulated

    def stop(self) -> None:
        self.stopped = True


class ExecutionError(RuntimeError):
    pass


class Executor:
    def __init__(self, config: Configuration, backend: Backend,
                 emit: Callable[..., None] = lambda *args, **kwargs: None):
        self.config = config
        self.backend = backend
        self.emit = emit
        self.faulted = False
        self.board: Board | None = None

    def run(self, plan: Plan, progress: Callable[[int, dict], None] | None = None) -> dict:
        if self.faulted:
            raise ExecutionError("This executor faulted. Reconcile the physical state before a new run.")
        self.board = Board.initial(plan.rings, plan.source)
        phase, index = "check_start_pose", 0
        try:
            self.emit("run_started", rings=plan.rings, move_count=len(plan.moves),
                      config_sha256=self.config.fingerprint, expected_state=self.board.snapshot())
            actual = self.backend.get_pose()
            if not actual.near(self.config.start_pose, self.config.position_tolerance_m,
                               self.config.angle_tolerance_deg):
                raise ExecutionError("The robot is not at the taught staging pose. No approach was issued.")
            for index, step in enumerate(plan.moves, 1):
                if self.board.snapshot() != step.before:
                    raise ExecutionError("Plan and expected state disagree.")
                self.board.check(step.move)
                for action in step.actions:
                    phase = action.phase
                    self.emit("action_started", move_index=index, move=asdict(step.move),
                              action=asdict(action))
                    if action.pose is not None:
                        self.backend.move_to(action.pose)
                        actual = self.backend.get_pose()
                        limits = (self.config.position_tolerance_m, self.config.angle_tolerance_deg)
                        if not actual.near(action.pose, *limits):
                            timeout = getattr(self.config, "pose_recheck_timeout_s", 0.0)
                            deadline = time.monotonic() + timeout
                            matching = 0
                            while time.monotonic() < deadline and matching < 3:
                                time.sleep(0.05)
                                actual = self.backend.get_pose()
                                matching = matching + 1 if actual.near(action.pose, *limits) else 0
                            if matching < 3:
                                raise ExecutionError(
                                    f"TCP did not settle. Target: {action.pose.values()}; "
                                    f"measured: {actual.values()}."
                                )
                    else:
                        value = self.backend.set_gripper(action.gripper_target,
                                                        action.accepted_gripper_range,
                                                        action.simulation_position)
                        low, high = action.accepted_gripper_range
                        if not low <= value <= high:
                            raise ExecutionError(f"Gripper feedback {value!r} is outside [{low}, {high}].")
                    self.emit("action_completed", move_index=index, phase=phase)
                # Command/feedback completion is evidence, not proof that the piece seated.
                self.board.apply(step.move)
                self.emit("move_committed", move_index=index, expected_state=self.board.snapshot())
                if progress:
                    progress(index, self.board.snapshot())
            phase = "return_to_staging"
            self.backend.move_to(plan.return_pose)
            if not self.backend.get_pose().near(plan.return_pose, self.config.position_tolerance_m,
                                                self.config.angle_tolerance_deg):
                raise ExecutionError("Final staging pose was not reached.")
            expected = self.board.snapshot()
            self.emit("run_completed", expected_state=expected, move_count=len(plan.moves))
            return expected
        except BaseException as error:
            self.faulted = True
            stop_error = None
            try:
                self.backend.stop()
            except Exception as stopped:
                stop_error = str(stopped)
            try:
                self.emit("run_failed", move_index=index, phase=phase, error=str(error),
                          stop_error=stop_error, expected_state=self.board.snapshot(),
                          physical_state="uncertain; inspect before restart")
            except Exception:
                pass  # An unavailable log must not suppress the stop attempt or original failure.
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            detail = f"Failed at move {index}, phase {phase}: {error}"
            if stop_error is not None:
                detail += f" Stop request was NOT acknowledged: {stop_error}"
            raise ExecutionError(detail) from error
