"""Measured geometry in the robot BASE frame. Metres and degrees throughout."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path


class ConfigurationError(ValueError):
    pass


def number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(f"{label} must be a finite measured number; got {value!r}.")
    return float(value)


def vector(value, length: int, label: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ConfigurationError(f"{label} must be a list of {length} numbers.")
    return tuple(number(x, f"{label}[{i}]") for i, x in enumerate(value))


def normalize_gripper_feedback(value: float) -> float:
    """Allow a small sensor offset at either end of normalized gripper travel."""
    endpoint_tolerance = 0.003
    if not -endpoint_tolerance <= value <= 1.0 + endpoint_tolerance:
        raise RuntimeError(f"Robot returned invalid gripper feedback: {value!r}.")
    return min(1.0, max(0.0, value))


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    z: float
    theta_x: float
    theta_y: float
    theta_z: float

    def values(self) -> tuple[float, ...]:
        return (self.x, self.y, self.z, self.theta_x, self.theta_y, self.theta_z)

    def near(self, other: "Pose", position_tolerance: float, angle_tolerance: float) -> bool:
        distance = math.dist(self.values()[:3], other.values()[:3])
        angles = [abs((a - b + 180) % 360 - 180)
                  for a, b in zip(self.values()[3:], other.values()[3:])]
        return distance <= position_tolerance and max(angles) <= angle_tolerance


@dataclass(frozen=True)
class Peg:
    x: float
    y: float
    base_z: float
    tip_z: float


@dataclass(frozen=True)
class Piece:
    thickness: float
    grasp_offset: tuple[float, ...]
    close_position: float
    grasp_range: tuple[float, ...]


class Configuration:
    def __init__(self, data: dict):
        try:
            self.profile = data["profile"]
            if self.profile not in ("simulation", "hardware"):
                raise ConfigurationError("profile must be simulation or hardware.")
            self.calibration_id = data["calibration_id"]
            if not isinstance(self.calibration_id, str) or not self.calibration_id.strip():
                raise ConfigurationError("Set calibration_id to identify your measured setup.")
            if data["coordinate_frame"] != "BASE":
                raise ConfigurationError("Only Kortex BASE-frame coordinates are supported.")
            self.orientation = vector(data["orientation_deg"], 3, "orientation_deg")
            self.start_pose = Pose(*vector(data["start_pose"], 6, "start_pose"))
            self.travel_z = number(data["travel_z_m"], "travel_z_m")
            self.clearance = number(data["clearance_m"], "clearance_m")
            self.tool_below_tcp = number(data["tool_below_tcp_m"], "tool_below_tcp_m")
            self.release_clearance = number(data["release_clearance_m"], "release_clearance_m")
            self.minimum = vector(data["workspace_m"]["min"], 3, "workspace_m.min")
            self.maximum = vector(data["workspace_m"]["max"], 3, "workspace_m.max")
            self.pegs = {name: Peg(*(number(p[k], f"pegs.{name}.{k}")
                                    for k in ("x", "y", "base_z", "tip_z")))
                         for name, p in data["pegs"].items()}
            self.pieces = {}
            for identifier, item in data["pieces"].items():
                self.pieces[int(identifier)] = Piece(
                    number(item["thickness_m"], f"pieces.{identifier}.thickness_m"),
                    vector(item["grasp_offset_m"], 3, f"pieces.{identifier}.grasp_offset_m"),
                    number(item["close_position"], f"pieces.{identifier}.close_position"),
                    vector(item["grasp_range"], 2, f"pieces.{identifier}.grasp_range"),
                )
            gripper = data["gripper"]
            self.open_position = number(gripper["open_position"], "gripper.open_position")
            self.open_tolerance = number(gripper["open_tolerance"], "gripper.open_tolerance")
            motion = data["motion"]
            for key in ("linear_speed_m_s", "angular_speed_deg_s", "timeout_s",
                        "position_tolerance_m", "angle_tolerance_deg", "gripper_timeout_s",
                        "gripper_settle_s", "gripper_stability_tolerance", "poll_interval_s"):
                setattr(self, key, number(motion[key], f"motion.{key}"))
            self._validate()
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            if isinstance(error, ConfigurationError):
                raise
            raise ConfigurationError(f"Invalid or incomplete configuration: {error}") from error
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.fingerprint = hashlib.sha256(canonical.encode()).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "Configuration":
        with Path(path).open(encoding="utf-8") as stream:
            return cls(json.load(stream))

    def _validate(self) -> None:
        if set(self.pegs) != {"A", "B", "C"}:
            raise ConfigurationError("Calibrate exactly pegs A, B and C.")
        if sorted(self.pieces) != list(range(1, len(self.pieces) + 1)) or not self.pieces:
            raise ConfigurationError("Calibrate pieces consecutively from 1 (smallest) to n.")
        if len({(p.x, p.y) for p in self.pegs.values()}) != 3:
            raise ConfigurationError("Peg centres must be distinct.")
        if any(p.tip_z <= p.base_z for p in self.pegs.values()):
            raise ConfigurationError("Each peg tip must be above its support surface.")
        if any(low >= high for low, high in zip(self.minimum, self.maximum)):
            raise ConfigurationError("Each workspace minimum must be below its maximum.")
        if self.clearance <= 0 or self.tool_below_tcp < 0 or self.release_clearance < 0:
            raise ConfigurationError("Clearance must be positive; offsets cannot be negative.")
        for key in ("linear_speed_m_s", "angular_speed_deg_s", "timeout_s",
                    "position_tolerance_m", "angle_tolerance_deg", "gripper_timeout_s",
                    "gripper_settle_s", "gripper_stability_tolerance", "poll_interval_s"):
            if getattr(self, key) <= 0:
                raise ConfigurationError(f"{key} must be positive.")
        if self.gripper_settle_s < 2 * self.poll_interval_s:
            raise ConfigurationError("Gripper settling needs at least three feedback samples.")
        if self.gripper_timeout_s <= self.gripper_settle_s:
            raise ConfigurationError("Gripper timeout must exceed settling duration.")
        if not 0 <= self.open_position <= 1 or not 0 < self.open_tolerance < 0.1:
            raise ConfigurationError("Invalid normalized open position or open tolerance.")
        for piece in self.pieces.values():
            low, high = piece.grasp_range
            if piece.thickness <= 0 or piece.grasp_offset[2] <= 0:
                raise ConfigurationError("Piece thickness and TCP height offset must be positive.")
            if not 0 <= low < high <= 1 or not 0 <= piece.close_position <= 1:
                raise ConfigurationError("Gripper values and grasp ranges must be within [0, 1].")
            gap = max(self.open_tolerance, self.gripper_stability_tolerance)
            if low - gap <= piece.close_position <= high + gap:
                raise ConfigurationError("The empty-jaw close target must lie outside the grasp range.")
            if low - gap <= self.open_position <= high + gap:
                raise ConfigurationError("The open position must lie outside the grasp range.")
        if abs(self.start_pose.z - self.travel_z) > 1e-9:
            raise ConfigurationError("The taught starting pose must be at travel_z_m.")
        reference = Pose(*self.start_pose.values()[:3], *self.orientation)
        if not self.start_pose.near(reference, 1e-9, 1e-6):
            raise ConfigurationError("The starting pose must use orientation_deg.")
        self.check_pose(self.start_pose)

    def check_pose(self, pose: Pose) -> None:
        values = pose.values()
        if not all(math.isfinite(v) for v in values):
            raise ConfigurationError("A pose contains non-finite values.")
        if any(v < low or v > high for v, low, high in
               zip(values[:3], self.minimum, self.maximum)):
            raise ConfigurationError(f"TCP pose is outside the configured workspace: {values}.")

    def height(self, pieces: list[int]) -> float:
        return sum(self.pieces[piece].thickness for piece in pieces)
