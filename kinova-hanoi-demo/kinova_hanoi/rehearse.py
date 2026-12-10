"""Rehearse Hanoi with empty jaws and manually taught free-space poses."""

import argparse
import getpass
import hashlib
import json
import os
import sys
from contextlib import closing
from pathlib import Path

from .config import ConfigurationError, Pose, number, vector
from .executor import Executor
from .kortex_driver import KortexDriver
from .model import PEGS, Board, moves
from .planner import Action, Plan, PlannedMove


class Rehearsal:
    position_tolerance_m = 0.002
    angle_tolerance_deg = 1.0
    angular_speed_deg_s = 5.0
    timeout_s = 60.0
    gripper_timeout_s = 8.0
    gripper_settle_s = 0.5
    gripper_stability_tolerance = 0.005
    poll_interval_s = 0.1
    gripper_tolerance = 0.02

    def __init__(self, data):
        if data["coordinate_frame"] != "BASE":
            raise ConfigurationError("Teach TCP poses in the Kortex BASE frame.")
        stations = data["stations"]
        if set(stations) != set(PEGS):
            raise ConfigurationError("Teach exactly stations A, B and C.")
        self.linear_speed_m_s = number(data["linear_speed_m_s"], "linear_speed_m_s")
        if not 0 < self.linear_speed_m_s <= 0.08:
            raise ConfigurationError("Choose a lab-approved rehearsal speed up to 0.08 m/s.")
        self.open_position = number(data["open_position"], "open_position")
        self.close_position = number(data["close_position"], "close_position")
        if not (0 <= self.open_position <= 1 and 0 <= self.close_position <= 1):
            raise ConfigurationError("Empty-gripper targets must be between 0 and 1.")
        if abs(self.open_position - self.close_position) <= 2 * self.gripper_tolerance:
            raise ConfigurationError("Teach distinct empty-gripper targets.")

        self.start_pose = Pose(*vector(stations["A"]["upper"], 6, "A.upper"))
        self.travel_z = self.start_pose.z
        self.orientation = self.start_pose.values()[3:]
        self.upper, self.lower = {}, {}
        for station, samples in stations.items():
            upper = Pose(*vector(samples["upper"], 6, f"{station}.upper"))
            lower = Pose(*vector(samples["lower"], 6, f"{station}.lower"))
            self.upper[station] = Pose(upper.x, upper.y, self.travel_z, *self.orientation)
            self.lower[station] = Pose(upper.x, upper.y, lower.z, *self.orientation)
            if not (upper.near(self.upper[station], self.position_tolerance_m, self.angle_tolerance_deg)
                    and lower.near(self.lower[station], self.position_tolerance_m, self.angle_tolerance_deg)):
                raise ConfigurationError(
                    f"Use one travel height and orientation, and teach {station}.lower directly below {station}.upper."
                )
            if self.travel_z - lower.z <= 2 * self.position_tolerance_m:
                raise ConfigurationError(f"Teach {station}.lower below the travel plane in clear space.")

        for index, station in enumerate(PEGS):
            if any(self.upper[station].near(self.upper[other], 2 * self.position_tolerance_m, 0)
                   for other in PEGS[:index]):
                raise ConfigurationError("Use distinct A, B and C stations.")
        self.fingerprint = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def check_pose(self, pose: Pose) -> None:
        taught = (*self.upper.values(), *self.lower.values())
        if not any(pose.near(target, self.position_tolerance_m, self.angle_tolerance_deg) for target in taught):
            raise ConfigurationError(f"TCP pose is outside the taught rehearsal endpoints: {pose.values()}.")

    def jaw_action(self, phase: str, target: float) -> Action:
        accepted = (max(0.0, target - self.gripper_tolerance), min(1.0, target + self.gripper_tolerance))
        return Action(phase, gripper_target=target, accepted_gripper_range=accepted, simulation_position=target)

    def plan(self, rings: int) -> Plan:
        if not 1 <= rings <= 4:
            raise ValueError("Rehearse 1 to 4 rings.")
        board = Board.initial(rings)
        steps = []
        for move in moves(rings):
            source, destination = move.source, move.destination
            actions = (
                Action("above_source", pose=self.upper[source]),
                self.jaw_action("open_before_pick", self.open_position),
                Action("lower_to_pick", pose=self.lower[source]),
                self.jaw_action("close_empty", self.close_position),
                Action("lift_from_source", pose=self.upper[source]),
                Action("transfer", pose=self.upper[destination]),
                Action("lower_to_place", pose=self.lower[destination]),
                self.jaw_action("open_empty", self.open_position),
                Action("retreat", pose=self.upper[destination]),
            )
            before = board.snapshot()
            board.apply(move)
            steps.append(PlannedMove(move, before, board.snapshot(), actions))
        return Plan(rings, "A", "C", tuple(steps), self.start_pose)


class RehearsalDriver(KortexDriver):
    def __init__(self, config: Rehearsal, ip: str, username: str, password: str):
        self._connect(config, ip, username, password)

    def set_gripper(self, target, accepted, simulated):
        super().set_gripper(target)
        return self.get_gripper()


def yorkcfr_login():
    from kinova_gen3.utilities import parseConnectionArguments

    argv = sys.argv
    try:
        sys.argv = argv[:1]
        args = parseConnectionArguments()
    finally:
        sys.argv = argv
    return args.ip, args.username, args.password


def teach(path: Path, namespace: str) -> None:
    from .ros2_backend import Ros2Backend

    if path.exists():
        raise FileExistsError(f"Choose a new pose file: {path}")
    data = {
        "coordinate_frame": "BASE",
        "linear_speed_m_s": float(input("Lab-approved speed in m/s (up to 0.08): ")),
        "open_position": float(input("Verified empty-gripper open target: ")),
        "close_position": float(input("Verified empty-gripper partial-close target: ")),
        "stations": {},
    }
    with closing(Ros2Backend(None, namespace)) as robot:
        for station in PEGS:
            data["stations"][station] = {}
            for level in ("upper", "lower"):
                input(f"Jog to {station}.{level} and press Enter to read the pose: ")
                pose = robot.get_pose().values()
                print(pose, flush=True)
                data["stations"][station][level] = pose
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2)
        output.write("\n")
    print(f"Taught poses saved to {path}.")
    Rehearsal(json.loads(path.read_text(encoding="utf-8")))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True, help="JSON containing six taught TCP poses")
    parser.add_argument("--rings", type=int, choices=range(1, 5), default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--teach", action="store_true", help="Read poses through the lab's running ROS2 server")
    mode.add_argument("--execute", action="store_true", help="Request live motion after reviewing the plan")
    parser.add_argument("--namespace", default="/", help="ROS2 namespace for teaching")
    login = parser.add_mutually_exclusive_group()
    login.add_argument("--ip", help="Kortex robot address")
    login.add_argument("--yorkcfr-defaults", action="store_true", help="Reuse the lab's configured robot login")
    parser.add_argument("--username", default="admin")
    args = parser.parse_args(argv)
    try:
        if args.teach:
            teach(args.poses, args.namespace)
            return 0
        config = Rehearsal(json.loads(args.poses.read_text(encoding="utf-8")))
        plan = config.plan(args.rings)
        if not args.execute:
            print(json.dumps(plan.to_dict(), indent=2))
            return 0
        if not (args.ip or args.yorkcfr_defaults):
            raise ValueError("Choose --ip or --yorkcfr-defaults for live execution.")
        for station in PEGS:
            print(f"{station} upper {config.upper[station].values()} lower {config.lower[station].values()}")
        for index, step in enumerate(plan.moves, 1):
            print(f"{index}. Ring {step.move.piece}, {step.move.source} -> {step.move.destination}")
        print("Final movement: return to A.upper.", flush=True)
        answer = input("At A.upper, empty gripper, taught paths clear and E-stop ready? Type RUN: ")
        if answer.strip() != "RUN":
            return 0
        if args.yorkcfr_defaults:
            ip, username, password = yorkcfr_login()
        else:
            ip, username = args.ip, args.username
            password = os.environ.get("KINOVA_PASSWORD") or getpass.getpass("Robot password: ")
        with closing(RehearsalDriver(config, ip, username, password)) as driver:
            Executor(config, driver).run(plan, lambda index, _: print(f"Completed transfer {index}.", flush=True))
        print("Rehearsal complete. Returned to A.upper.")
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"Rehearsal stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
