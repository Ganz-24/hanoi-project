"""Kortex operations behind the ROS2 bridge. No robot imports at module import time."""

import math
import threading
import time
from collections import deque
from contextlib import ExitStack

from .config import Configuration, Pose, normalize_gripper_feedback


def wait_for_action(base, messages, send, timeout: float, *, action_type=None) -> None:
    """An abort is a failure, never equivalent to an ACTION_END notification."""
    finished = threading.Event()
    outcome = []

    def notification(message):
        if action_type is not None and message.handle.action_type != action_type:
            return
        event = message.action_event
        if event in (messages.ACTION_END, messages.ACTION_ABORT) and not finished.is_set():
            outcome.append(message)
            finished.set()

    handle = base.OnNotificationActionTopic(notification, messages.NotificationOptions())
    try:
        send()
        if not finished.wait(timeout):
            raise TimeoutError("Kortex motion timed out.")
        if outcome[0].action_event != messages.ACTION_END:
            raise RuntimeError(f"Kortex aborted the requested motion. Notification: {outcome[0]}")
    except BaseException:
        try:
            base.Stop()
        except Exception:
            pass
        raise
    finally:
        base.Unsubscribe(handle)


def wait_for_gripper(read, timeout: float, settle: float, tolerance: float,
                     poll: float, clock=time.monotonic, sleep=time.sleep) -> float:
    """Wait for a window of settled feedback; the controller checks the grasp range."""
    started = clock()
    samples = deque()
    while clock() - started < timeout:
        value = float(read())
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise RuntimeError("Invalid normalized gripper position.")
        now = clock()
        samples.append((now, value))
        # Keep the oldest sample needed to cover the full settling interval.
        while len(samples) > 1 and now - samples[1][0] >= settle:
            samples.popleft()
        if now - samples[0][0] >= settle:
            values = [sample[1] for sample in samples]
            if max(values) - min(values) <= tolerance:
                return value
        sleep(poll)
    raise TimeoutError("The gripper did not settle before its timeout.")


class KortexDriver:
    def __init__(self, config: Configuration, ip: str, username: str, password: str):
        if config.profile != "hardware":
            raise ValueError("The lab bridge requires a measured hardware profile.")
        self._connect(config, ip, username, password)

    def _connect(self, config, ip: str, username: str, password: str) -> None:
        self.config = config
        self.resources = ExitStack()
        self.base = None
        self.faulted = False
        try:
            from kortex_api.TCPTransport import TCPTransport
            from kortex_api.RouterClient import RouterClient
            from kortex_api.SessionManager import SessionManager
            from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
            from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
            from kortex_api.autogen.messages import Base_pb2, Common_pb2, Session_pb2

            self.messages = Base_pb2
            self.common = Common_pb2
            transport = TCPTransport()
            self.resources.callback(transport.disconnect)
            transport.connect(ip, 10000)
            router = RouterClient(transport, RouterClient.basicErrorCallback)
            manager = SessionManager(router)
            session = Session_pb2.CreateSessionInfo()
            session.username, session.password = username, password
            session.session_inactivity_timeout = 60000
            session.connection_inactivity_timeout = 2000
            manager.CreateSession(session)
            self.resources.callback(manager.CloseSession)
            self.base = BaseClient(router)
            self.cyclic = BaseCyclicClient(router)
            # Read-only startup. Changing modes or homing is not part of connection.
            if self.base.GetServoingMode().servoing_mode != Base_pb2.SINGLE_LEVEL_SERVOING:
                raise RuntimeError("Use the lab procedure to select single-level servoing before running.")
            self.get_pose()
            self.get_gripper()
        except BaseException:
            self.resources.close()
            raise

    def get_pose(self) -> Pose:
        feedback = self.cyclic.RefreshFeedback()
        if feedback.base.fault_bank_a or feedback.base.fault_bank_b:
            raise RuntimeError("The robot reports a base fault.")
        state = feedback.base
        pose = Pose(state.tool_pose_x, state.tool_pose_y, state.tool_pose_z,
                    state.tool_pose_theta_x, state.tool_pose_theta_y, state.tool_pose_theta_z)
        if not all(math.isfinite(value) for value in pose.values()):
            raise RuntimeError("Non-finite TCP feedback.")
        return pose

    def get_gripper(self) -> float:
        request = self.messages.GripperRequest()
        request.mode = self.messages.GRIPPER_POSITION
        fingers = self.base.GetMeasuredGripperMovement(request).finger
        if len(fingers) != 1:
            raise RuntimeError("Expected one normalized gripper channel; confirm the installed gripper/API.")
        return normalize_gripper_feedback(float(fingers[0].value))

    def _check_segment(self, current: Pose, target: Pose) -> None:
        cfg = self.config
        cfg.check_pose(current)
        cfg.check_pose(target)
        for pose in (current, target):
            fixed = Pose(pose.x, pose.y, pose.z, *cfg.orientation)
            if not pose.near(fixed, cfg.position_tolerance_m, cfg.angle_tolerance_deg):
                raise RuntimeError("This controller only moves with the calibrated fixed orientation.")
        # Any horizontal travel happens at the common clearance plane.
        lateral = math.hypot(current.x - target.x, current.y - target.y)
        if lateral > cfg.position_tolerance_m and (abs(current.z - cfg.travel_z) > cfg.position_tolerance_m or
                              abs(target.z - cfg.travel_z) > cfg.position_tolerance_m):
            raise RuntimeError("Horizontal motion is only allowed at the calibrated travel height.")
        if max(current.z, target.z) > cfg.travel_z + cfg.position_tolerance_m:
            raise RuntimeError("Requested segment exceeds the calibrated travel plane.")

    def move_to(self, target: Pose) -> None:
        if self.faulted:
            raise RuntimeError("Bridge is faulted; inspect the rig and restart after reconciliation.")
        cfg, messages = self.config, self.messages
        current = self.get_pose()
        self._check_segment(current, target)
        if current.near(target, 1e-6, 1e-4):
            return
        trajectory = messages.WaypointList()
        trajectory.duration = 0.0
        trajectory.use_optimal_blending = False
        for index, pose in enumerate((current, target)):
            waypoint = trajectory.waypoints.add()
            waypoint.name = f"hanoi_{index}"
            cartesian = waypoint.cartesian_waypoint
            for key, value in zip(("x", "y", "z", "theta_x", "theta_y", "theta_z"), pose.values()):
                setattr(cartesian.pose, key, value)
            cartesian.reference_frame = self.common.CARTESIAN_REFERENCE_FRAME_BASE
            cartesian.blending_radius = 0.0
            cartesian.maximum_linear_velocity = cfg.linear_speed_m_s
            cartesian.maximum_angular_velocity = cfg.angular_speed_deg_s
        report = self.base.ValidateWaypointList(trajectory)
        if report.trajectory_error_report.trajectory_error_elements:
            raise RuntimeError(f"Kortex rejected the Cartesian segment: {report.trajectory_error_report}")
        wait_for_action(self.base, messages,
                        lambda: self.base.ExecuteWaypointTrajectory(trajectory), cfg.timeout_s,
                        action_type=messages.EXECUTE_WAYPOINT_LIST)
        deadline = time.monotonic() + 1.0
        matching_samples = 0
        while time.monotonic() < deadline:
            if self.faulted:
                raise RuntimeError("Motion was stopped by another request.")
            if self.get_pose().near(target, cfg.position_tolerance_m, cfg.angle_tolerance_deg):
                matching_samples += 1
                if matching_samples >= 3:
                    return
            else:
                matching_samples = 0
            time.sleep(0.05)
        raise RuntimeError("TCP feedback did not settle at the motion target.")

    def set_gripper(self, value: float) -> None:
        if self.faulted:
            raise RuntimeError("Bridge is faulted.")
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Gripper command must be in [0, 1].")
        command = self.messages.GripperCommand()
        command.mode = self.messages.GRIPPER_POSITION
        finger = command.gripper.finger.add()
        finger.finger_identifier, finger.value = 1, value
        self.base.SendGripperCommand(command)
        cfg = self.config
        def read_unless_stopped():
            if self.faulted:
                raise RuntimeError("Gripper operation was stopped.")
            return self.get_gripper()

        wait_for_gripper(read_unless_stopped, cfg.gripper_timeout_s, cfg.gripper_settle_s,
                         cfg.gripper_stability_tolerance, cfg.poll_interval_s)
        if self.faulted:
            raise RuntimeError("Gripper operation was interrupted.")

    def stop(self) -> None:
        self.faulted = True
        self.base.Stop()

    def close(self) -> None:
        self.resources.close()
