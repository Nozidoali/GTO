# Resynthesis of a block of commuting rotations, equal to the block up to a global phase.

from . import _core
from .pauli import Rotations


# Merges equal axes, then reduces the T rotations by TOHPE and FastTODD. Without todd the block is only merged.
def resynthesize(block: Rotations, todd: bool = True) -> Rotations:
    return _core.resynthesize(block, todd)


def merge(block: Rotations) -> Rotations:
    return _core.resynthesize(block, False)
