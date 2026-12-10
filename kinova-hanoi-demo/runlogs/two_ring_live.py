import argparse
import json
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

from kinova_hanoi.cli import Journal
from kinova_hanoi.config import Pose
from kinova_hanoi.model import Board, moves
from kinova_hanoi.rehearse import Rehearsal, RehearsalDriver, yorkcfr_login

parser = argparse.ArgumentParser(description="Supervised two-ring trial")
parser.add_argument("--rings", type=int, choices=(2, 3, 4), default=2)
parser.add_argument("--ring3-close", type=float)
parser.add_argument("--ring4-close", type=float)
parser.add_argument("--execute", action="store_true")
args = parser.parse_args()

ring1 = json.loads(Path("runlogs/rotated-board-inboard.json").read_text())
ring2 = {
    "A": (0.357635915, 0.242304623, 0.019129924),
    "C": (0.357145250, 0.065480545, 0.018038973),
}
seated = {1: ring1, 2: ring2}
close = {1: 0.70, 2: 0.58}
observed_grip = {1: 0.70123, 2: 0.54383}
angles = tuple(ring1["A"][3:])
travel_z = ring1["A_clear"][2]
if args.rings >= 3:
    calibration_path = Path("runlogs/three-ring-calibration.json")
    if not calibration_path.is_file():
        raise SystemExit("Record ring 2 on B and ring 3 on A and C first.")
    measured = json.loads(calibration_path.read_text())
    for name in ("ring2_B", "ring3_A", "ring3_C", "ring3_clear"):
        pose = Pose(*measured[name]["pose"])
        if not pose.near(Pose(pose.x, pose.y, pose.z, *angles), 0.002, 1.0):
            raise SystemExit(f"{name}: wrist tilt differs from the taught orientation.")
    if measured["ring3_clear"]["pose"][2] > travel_z + 0.002:
        raise SystemExit("Ring 3 clearance was recorded above the current travel height.")
    seated[2]["B"] = measured["ring2_B"]["pose"][:3]
    seated[3] = {peg: measured[f"ring3_{peg}"]["pose"][:3] for peg in ("A", "C")}
    samples = [measured[f"ring3_{peg}"]["jaw"] for peg in ("A", "C")]
    observed_grip[3] = sum(samples) / len(samples)
    if args.execute and args.ring3_close is None:
        raise SystemExit("Supply the verified ring 3 close target with --ring3-close.")
    if args.ring3_close is not None:
        if not max(samples) < args.ring3_close <= 1:
            raise SystemExit("Ring 3 close target must exceed the loaded readings and be at most 1.")
        close[3] = args.ring3_close

if args.rings == 4:
    calibration_path = Path("runlogs/four-ring-calibration.json")
    if not calibration_path.is_file():
        raise SystemExit("Record ring 3 on B and ring 4 on C, with loaded clearance on A and C.")
    measured = json.loads(calibration_path.read_text())
    for name in ("ring3_B", "ring4_A", "ring4_C", "ring4_A_clear", "ring4_C_clear"):
        pose = Pose(*measured[name]["pose"])
        if not pose.near(Pose(pose.x, pose.y, pose.z, *angles), 0.002, 1.0):
            raise SystemExit(f"{name}: wrist tilt differs from the taught orientation.")
    for peg in ("A", "C"):
        if measured[f"ring4_{peg}_clear"]["pose"][2] > travel_z + 0.002:
            raise SystemExit(f"Ring 4 clearance on {peg} was recorded above travel height.")
    seated[3]["B"] = measured["ring3_B"]["pose"][:3]
    seated[4] = {peg: measured[f"ring4_{peg}"]["pose"][:3] for peg in ("A", "C")}
    samples = [measured[f"ring4_{peg}"]["jaw"] for peg in ("A", "C")]
    observed_grip[4] = sum(samples) / len(samples)
    if args.execute and args.ring4_close is None:
        raise SystemExit("Supply the verified ring 4 close target with --ring4-close.")
    if args.ring4_close is not None:
        if not max(samples) < args.ring4_close <= 1:
            raise SystemExit("Ring 4 close target must exceed the loaded readings and be at most 1.")
        close[4] = args.ring4_close

def seat(piece, peg, depth):
    x, y, z = seated[piece][peg][:3]
    return Pose(x, y, z + depth * 0.02032, *angles)

def above(pose):
    return Pose(pose.x, pose.y, travel_z, *angles)

board = Board.initial(args.rings)
steps = []
for step in moves(args.rings):
    pick = seat(step.piece, step.source, len(board.pegs[step.source]) - 1)
    place = seat(step.piece, step.destination, len(board.pegs[step.destination]))
    steps.append((step, pick, place))
    board.apply(step)
    print(f"{len(steps)}. Ring {step.piece} {step.source} -> {step.destination}: "
          f"pick {pick.values()[:3]}, seat {place.values()[:3]}")

total = len(steps)
print(f"Travel Z: {travel_z:.6f} m. Jaw targets: {close}.")
if not args.execute:
    raise SystemExit(0)

driver_data = json.loads(Path("runlogs/rehearsal-normalized.json").read_text())
driver_data["linear_speed_m_s"] = 0.01
cfg = Rehearsal(driver_data)

class TrialDriver(RehearsalDriver):
    def get_pose(self):
        pose = super().get_pose()
        x, y, z, rx, ry, rz = pose.values()
        alternative = (rx + 180.0, 180.0 - ry, rz + 180.0)

        def angle_error(values):
            return max(abs((value - target + 180.0) % 360.0 - 180.0)
                       for value, target in zip(values, angles))

        if angle_error(alternative) < angle_error((rx, ry, rz)):
            wrapped = tuple((value + 180.0) % 360.0 - 180.0 for value in alternative)
            return Pose(x, y, z, *wrapped)
        return pose

    segment = None

    def _check_segment(self, current, target):
        start, end = self.segment
        if target != end or not current.near(start, 0.002, 1.0):
            raise RuntimeError("Arm moved from the reviewed segment start.")

    def get_gripper(self):
        request = self.messages.GripperRequest()
        request.mode = self.messages.GRIPPER_POSITION
        fingers = self.base.GetMeasuredGripperMovement(request).finger
        if len(fingers) != 1:
            raise RuntimeError("Expected one jaw feedback channel.")
        value = float(fingers[0].value)
        if not -0.01 <= value <= 1.01:
            raise RuntimeError(f"Invalid jaw feedback: {value}")
        return min(1.0, max(0.0, value))

board = Board.initial(args.rings)
log_path = Path(mkdtemp(prefix={2: "two-ring-", 3: "three-ring-", 4: "four-ring-"}[args.rings], dir="runlogs")) / "run.jsonl"
print("Journal:", log_path)

with closing(Journal(log_path)) as journal, closing(TrialDriver(cfg, *yorkcfr_login())) as robot:
    start = robot.get_pose()
    print("Current TCP:", start.values())
    aligned = Pose(start.x, start.y, start.z, *angles)
    a_at_start_height = Pose(*ring1["A"][:2], start.z, *angles)
    near_a = (
        (start.z >= travel_z - 0.030 and start.near(a_at_start_height, 0.030, 12.0))
        or (start.z >= travel_z - 0.040 and start.near(a_at_start_height, 0.010, 1.0))
    )
    near_c_clear = start.near(Pose(*ring1["C_clear"]), 0.002, 1.0)
    already_aligned = start.near(aligned, 0.002, 1.0)
    known_start = near_a or (already_aligned and near_c_clear)
    start_over_a = above(steps[0][1])
    crossing_z = max(start.z, travel_z)
    stage = Pose(start.x, start.y, crossing_z, *start.values()[3:])
    stage_with_tilt = Pose(start.x, start.y, crossing_z, *angles)
    over_a = Pose(start_over_a.x, start_over_a.y, crossing_z, *angles)
    print("Vertical staging target:", stage.values())

    def log(event, message, **data):
        journal.emit(event, message=message, **data)
        print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)

    def move(current, target, message, speed=0.07):
        actual = robot.get_pose()
        if not actual.near(current, 0.002, 1.0):
            raise RuntimeError("TCP moved from the expected segment start.")
        if actual.near(target, 0.002, 1.0):
            log("motion_skipped", f"{message} Already in position.", target=target.values())
            return target
        log("motion_started", message, target=target.values(), speed_m_s=speed)
        cfg.linear_speed_m_s = speed
        robot.segment = (current, target)
        robot.move_to(target)
        return target

    def jaws(target, message):
        log("jaw_started", message, target=target)
        value = robot.set_gripper(target, (0.0, 1.0), target)
        log("jaw_feedback", f"Jaw feedback: {value:.5f}", target=target, measured=value)
        if target == 0 and value > 0.02:
            raise RuntimeError("Jaw opening did not reach the expected position.")
        return value

    try:
        log("run_started", f"Starting board: {board.snapshot()}", expected_state=board.snapshot())
        current = robot.get_pose()
        if not current.near(start, 0.002, 1.0):
            raise RuntimeError("Arm moved after approach review.")
        route = []
        cursor = current
        for label, target in (
            ("Lift vertically at the current XY", stage),
            ("Restore the taught tilt", stage_with_tilt),
            ("Cross above A", over_a),
            ("Settle at A.upper", start_over_a),
        ):
            if not cursor.near(target, 0.002, 1.0):
                route.append((label, target))
                cursor = target

        if route:
            guess = robot.base.GetMeasuredJointAngles()
            fields = ("x", "y", "z", "theta_x", "theta_y", "theta_z")
            for label, target in route:
                request = robot.messages.IKData()
                request.guess.CopyFrom(guess)
                for field, value in zip(fields, target.values()):
                    setattr(request.cartesian_pose, field, value)
                try:
                    guess = robot.base.ComputeInverseKinematics(request)
                except Exception as error:
                    raise RuntimeError(f"Staging IK rejected {label}: {error}") from error
                log("staging_waypoint", f"{label}: {target.values()}", target=target.values())

            if not known_start and input(
                "Verify empty jaws and clearance along the printed staging route. Type STAGE: "
            ).strip() != "STAGE":
                raise SystemExit("Staging cancelled.")

            for label, target in route:
                current = move(current, target, label, speed=0.02)

        for piece in range(2, args.rings + 1):
            target = close[piece]
            empty = jaws(target, f"Checking ring {piece} close target in clear air.")
            if abs(empty - target) > 0.02:
                raise RuntimeError(f"Empty jaws did not reach the ring {piece} trial target.")
        jaws(0.0, "Opening jaws in clear air.")

        for index, (step, pick, place) in enumerate(steps, 1):
            board.check(step)
            route = f"{step.source} -> {step.destination}"
            log("transfer_started", f"Transfer {index}/{total}: ring {step.piece}, {route}.", index=index)
            current = move(current, above(pick), f"Aligning above {step.source}.", 0.07)
            current = move(current, pick, "Lowering to pickup.", 0.07)
            jaws(close[step.piece], f"Closing on ring {step.piece}. Taught reading: {observed_grip[step.piece]:.5f}.")
            current = move(current, above(pick), "Lifting from pickup.", 0.07)
            current = move(current, above(place), f"Moving {route}.", 0.07)
            current = move(current, place, "Lowering to seat.")
            jaws(0.0, "Releasing the seated piece.")
            current = move(current, above(place), "Retreating vertically.")
            board.apply(step)
            log("move_committed",
                f"Completed {index}/{total}. {total - index} remaining. Board: {board.snapshot()}",
                expected_state=board.snapshot())
        log("run_completed", f"{total} transfers complete. Arm above C.", expected_state=board.snapshot())
    except BaseException as error:
        try:
            robot.stop()
        except Exception as stop_error:
            print("Stop failed:", stop_error)
        log("run_failed", f"Trial stopped: {error}", expected_state=board.snapshot())
        raise
