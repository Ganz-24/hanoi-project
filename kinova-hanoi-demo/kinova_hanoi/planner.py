"""Convert legal moves to vertical approaches and high-level transfers."""

from dataclasses import asdict, dataclass

from .config import Configuration, ConfigurationError, Pose
from .model import Board, Move, moves


@dataclass(frozen=True)
class Action:
    phase: str
    pose: Pose | None = None
    gripper_target: float | None = None
    accepted_gripper_range: tuple[float, float] | None = None
    simulation_position: float | None = None


@dataclass(frozen=True)
class PlannedMove:
    move: Move
    before: dict[str, list[int]]
    after: dict[str, list[int]]
    actions: tuple[Action, ...]


@dataclass(frozen=True)
class Plan:
    rings: int
    source: str
    destination: str
    moves: tuple[PlannedMove, ...]
    return_pose: Pose

    def to_dict(self) -> dict:
        return asdict(self)


def plan_move(config: Configuration, board: Board, move: Move) -> PlannedMove:
    board.check(move)
    source = config.pegs[move.source]
    destination = config.pegs[move.destination]
    piece = config.pieces[move.piece]
    dx, dy, dz = piece.grasp_offset
    pick_bottom = source.base_z + config.height(board.pegs[move.source][:-1])
    place_bottom = destination.base_z + config.height(board.pegs[move.destination])
    pick = Pose(source.x + dx, source.y + dy, pick_bottom + dz, *config.orientation)
    place = Pose(destination.x + dx, destination.y + dy,
                 place_bottom + dz + config.release_clearance, *config.orientation)
    source_above = Pose(pick.x, pick.y, config.travel_z, *config.orientation)
    destination_above = Pose(place.x, place.y, config.travel_z, *config.orientation)

    after = Board(board.snapshot())
    after.apply(move)
    # Include the new destination stack so retreat also clears the changed layout.
    # The lowest point of the carried piece AND the gripper must clear obstacles.
    obstacle_top = max(max(peg.tip_z, peg.base_z + config.height(board.pegs[name]),
                          peg.base_z + config.height(after.pegs[name]))
                       for name, peg in config.pegs.items())
    lowest_carried = config.travel_z - max(dz, config.tool_below_tcp)
    if lowest_carried < obstacle_top + config.clearance:
        raise ConfigurationError("Travel height does not clear peg tips/stacks with the held piece.")
    for pose, peg in ((pick, source), (place, destination)):
        if pose.z > config.travel_z:
            raise ConfigurationError("A pickup or placement pose is above travel height.")
        if pose.z - config.tool_below_tcp < peg.base_z:
            raise ConfigurationError("The configured gripper extends into the support surface.")

    opening = (max(0.0, config.open_position - config.open_tolerance),
               min(1.0, config.open_position + config.open_tolerance))
    actions = (
        Action("above_source", pose=source_above),
        Action("open_before_pick", gripper_target=config.open_position,
               accepted_gripper_range=opening, simulation_position=config.open_position),
        Action("lower_to_pick", pose=pick),
        Action("grasp", gripper_target=piece.close_position,
               accepted_gripper_range=piece.grasp_range,
               simulation_position=sum(piece.grasp_range) / 2),
        Action("lift_from_source", pose=source_above),
        Action("transfer", pose=destination_above),
        Action("lower_to_place", pose=place),
        Action("release", gripper_target=config.open_position,
               accepted_gripper_range=opening, simulation_position=config.open_position),
        Action("retreat", pose=destination_above),
    )
    for action in actions:
        if action.pose:
            config.check_pose(action.pose)
    return PlannedMove(move, board.snapshot(), after.snapshot(), actions)


def build_plan(config: Configuration, n: int, source: str = "A", destination: str = "C",
               max_moves: int = 10000) -> Plan:
    sequence = moves(n, source, destination)
    if n > max_moves.bit_length() or (1 << n) - 1 > max_moves:
        raise ValueError(f"This solve exceeds the {max_moves}-move limit; increase --max-moves deliberately.")
    if set(range(1, n + 1)) - config.pieces.keys():
        raise ConfigurationError(f"The configuration does not define every piece 1 through {n}.")
    board = Board.initial(n, source)
    planned = []
    for move in sequence:
        step = plan_move(config, board, move)
        planned.append(step)
        board.apply(move)
    return Plan(n, source, destination, tuple(planned), config.start_pose)
