"""Run with `python -m kinova_hanoi`; default execution is an offline dry run."""

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .config import Configuration
from .executor import DryRunBackend, Executor
from .planner import build_plan

DEFAULT_CONFIG = Path(__file__).parent / "profiles" / "simulation.json"


class Journal:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("x", encoding="utf-8")

    def emit(self, event: str, **data):
        entry = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **data}
        self.stream.write(json.dumps(entry, allow_nan=False) + "\n")
        self.stream.flush()

    def close(self):
        self.stream.close()


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Kinova Tower of Hanoi: offline planning and lab execution")
    sub = root.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        command = sub.add_parser(name)
        command.add_argument("--rings", type=int, default=3)
        command.add_argument("--source", choices=("A", "B", "C"), default="A")
        command.add_argument("--destination", choices=("A", "B", "C"), default="C")
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        command.add_argument("--max-moves", type=int, default=10000)
        if name == "plan":
            command.add_argument("--output", type=Path, help="Optional full JSON pose/action plan")
        else:
            command.add_argument("--backend", choices=("dry-run", "ros2"), default="dry-run")
            command.add_argument("--namespace", default="/hanoi_lab")
            command.add_argument("--log", type=Path, help="New JSONL log; existing logs are never overwritten")
    probe = sub.add_parser("probe", help="Read TCP pose and gripper feedback without commanding motion")
    probe.add_argument("--namespace", default="/hanoi_lab")
    probe.add_argument("--output", type=Path)
    return root


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    backend, journal = None, None
    try:
        if args.command == "probe":
            from .ros2_backend import Ros2Backend
            backend = Ros2Backend(None, args.namespace)
            data = {"coordinate_frame": "BASE", "position_units": "metres",
                    "angle_units": "degrees", "pose": backend.get_pose().values(),
                    "gripper_position": backend.get_gripper()}
            text = json.dumps(data, indent=2)
            print(text)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(text + "\n", encoding="utf-8")
            return 0
        config = Configuration.load(args.config)
        if args.max_moves < 1:
            raise ValueError("--max-moves must be positive.")
        # Validate ALL moves/poses before creating a robot client.
        plan = build_plan(config, args.rings, args.source, args.destination, args.max_moves)
        print(f"Profile: {config.profile}; {args.rings} pieces; {len(plan.moves)} optimal moves")
        if args.command == "plan":
            for index, step in enumerate(plan.moves, 1):
                print(f"{index:2}: piece {step.move.piece}, {step.move.source} -> {step.move.destination}")
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                payload = {"config_sha256": config.fingerprint, "plan": plan.to_dict()}
                args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                print(f"Full action/pose plan: {args.output}")
            return 0
        if args.backend == "ros2":
            from .ros2_backend import Ros2Backend
            if config.profile != "hardware":
                raise ValueError("ROS2 execution refuses simulation geometry. Supply measured --config.")
        log_path = args.log or Path("runlogs") / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{uuid.uuid4().hex[:8]}.jsonl")
        journal = Journal(log_path)
        print(f"Backend: {args.backend}; log: {log_path}")
        if args.backend == "ros2":
            backend = Ros2Backend(config, args.namespace)
        else:
            backend = DryRunBackend(config)
            print("OFFLINE COMMAND SIMULATION: no contact, dynamics or robot kinematics are simulated.")
        executor = Executor(config, backend, journal.emit)
        expected = executor.run(plan, lambda index, state: print(f"Move {index:2}/{len(plan.moves)}: {state}"))
        print(f"Completed {len(plan.moves)} moves. Expected final state: {expected}")
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Inspect the physical setup before starting another hardware run.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    finally:
        if backend is not None and hasattr(backend, "close"):
            backend.close()
        if journal is not None:
            journal.close()
