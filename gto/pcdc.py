# The swap tests: whether two blocks of commuting rotations commute as operators. Only "YES" allows a swap.

from . import _core
from .constant import MAX_RHO, MAX_SECTORS
from .pauli import Rotations

Answer = tuple[str, int]   # "YES", "NO" or "UNKNOWN", and the rank rho

ORACLES = {"commute": _core.Oracle.COMMUTE, "mcr": _core.Oracle.MCR, "pcdc": _core.Oracle.PCDC}

commute = _core.commute   # every rotation of U commutes with every rotation of V


# The PCDC criterion, exact up to the limits MAX_RHO and MAX_SECTORS.
def pcdc(U: Rotations, V: Rotations) -> Answer:
    return _core.pcdc(U, V, MAX_RHO, MAX_SECTORS)


# Ordinary commutation or the MCR pattern: A, B against C, D with D = +-ABC.
def mcr(U: Rotations, V: Rotations) -> Answer:
    return _core.mcr(U, V, MAX_RHO, MAX_SECTORS)
