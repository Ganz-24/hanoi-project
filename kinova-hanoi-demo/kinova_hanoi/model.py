"""Legal puzzle state and optimal moves; independent of robot libraries."""

from dataclasses import dataclass
from typing import Iterator

PEGS = ("A", "B", "C")


@dataclass(frozen=True)
class Move:
    piece: int  # 1 is the smallest piece.
    source: str
    destination: str


def moves(n: int, source: str = "A", destination: str = "C") -> Iterator[Move]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("The number of pieces must be a positive integer.")
    if source not in PEGS or destination not in PEGS or source == destination:
        raise ValueError("Source and destination must be different pegs A, B or C.")
    auxiliary = next(p for p in PEGS if p not in (source, destination))

    def recurse(count: int, src: str, dst: str, aux: str) -> Iterator[Move]:
        if count == 0:
            return
        yield from recurse(count - 1, src, aux, dst)
        yield Move(count, src, dst)
        yield from recurse(count - 1, aux, dst, src)

    return recurse(n, source, destination, auxiliary)


class Board:
    """Stacks are ordered bottom to top. This is EXPECTED physical state."""

    def __init__(self, pegs: dict[str, list[int]]):
        self.pegs = {key: list(stack) for key, stack in pegs.items()}
        self.validate()

    @classmethod
    def initial(cls, n: int, source: str = "A") -> "Board":
        moves(n, source, next(p for p in PEGS if p != source))
        return cls({p: list(range(n, 0, -1)) if p == source else [] for p in PEGS})

    def validate(self) -> None:
        if set(self.pegs) != set(PEGS):
            raise ValueError("A board must have exactly pegs A, B and C.")
        pieces = [d for stack in self.pegs.values() for d in stack]
        if any(isinstance(d, bool) or not isinstance(d, int) for d in pieces):
            raise ValueError("Piece identifiers must be integers.")
        if sorted(pieces) != list(range(1, len(pieces) + 1)):
            raise ValueError("Pieces must be unique and numbered 1 through n.")
        for stack in self.pegs.values():
            if any(lower <= upper for lower, upper in zip(stack, stack[1:])):
                raise ValueError("A larger piece cannot sit on a smaller piece.")

    def check(self, move: Move) -> None:
        if move.source not in PEGS or move.destination not in PEGS:
            raise ValueError("Unknown peg.")
        if move.source == move.destination:
            raise ValueError("A move must change pegs.")
        source = self.pegs[move.source]
        destination = self.pegs[move.destination]
        if not source or source[-1] != move.piece:
            raise ValueError("Only the top piece on the source peg can move.")
        if destination and destination[-1] < move.piece:
            raise ValueError("A larger piece cannot be placed on a smaller piece.")

    def apply(self, move: Move) -> None:
        self.check(move)
        self.pegs[move.source].pop()
        self.pegs[move.destination].append(move.piece)

    def snapshot(self) -> dict[str, list[int]]:
        return {p: list(self.pegs[p]) for p in PEGS}
