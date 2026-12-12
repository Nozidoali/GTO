# Paulis and Pauli rotations. A rotation is exp(-i angle pi/8 P) with the angle in units of pi/4, so T is ("Z", 1)
# and S is ("Z", 2). An Angle adds free angles, the values of rz gates, to a multiple of pi/4.

import math, random
from typing import Union

from ._core import Angle, Clifford, Pauli, PauliRotation, split

AngleLike = Union[int, Angle]
Rotations = list[PauliRotation]   # in time order


def radians(a: AngleLike) -> float:   # the rz angle
    if isinstance(a, Angle):
        return a.k * math.pi / 4 + sum(c * v for v, c in a.free)
    return a * math.pi / 4


# A random Clifford of the given number of rotations by pi/4 about Z_a, X_a or Z_a Z_b.
def random_clifford(n: int, gates: int, rng: random.Random) -> Clifford:
    clifford = Clifford(n)
    for _ in range(gates):
        a, b = rng.sample(range(n), 2)
        kind = rng.randrange(3)

        letters = ["I"] * n
        letters[a] = "ZXZ"[kind]
        if kind == 2:
            letters[b] = "Z"
        clifford.append(PauliRotation("".join(letters), 2))
    return clifford
