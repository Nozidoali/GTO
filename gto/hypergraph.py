# The gain hypergraph and the reordering it guides. An edge holds rotations that lose T gates in one block.

from concurrent.futures import ThreadPoolExecutor

from . import _core
from .constant import LONG, MAX_RHO, MAX_SECTORS, WEIGHT, WINDOW
from .pauli import Rotations
from .pcdc import ORACLES


# The edges as [(members, gain)].
def gains(rotations: Rotations, todd: bool = True) -> list[tuple[list[int], int]]:
    return _core.gains(rotations, todd)


# The rotations reordered to raise the potential, every swap of blocks certified by the oracle. A long sequence is
# cut into windows, offset by shift, that are reordered in parallel.
def climb(rotations: Rotations, oracle: str = "pcdc", todd: bool = True, seed: int = 0, shift: int = 0) -> Rotations:
    def one(part: Rotations, s: int) -> Rotations:
        return _core.climb(part, ORACLES[oracle], todd, MAX_RHO, MAX_SECTORS, WEIGHT, s)

    if len(rotations) <= LONG:
        return one(rotations, seed)
    cuts = sorted({0, len(rotations), *range(shift % WINDOW, len(rotations), WINDOW)})
    parts = [rotations[a:b] for a, b in zip(cuts, cuts[1:])]
    with ThreadPoolExecutor(len(parts)) as pool:
        out = pool.map(lambda k: one(parts[k], seed + k if seed else 0), range(len(parts)))
    return [r for part in out for r in part]
