# The circuit: Pauli rotations on n qubits in time order, with QASM in and out and simulation for verification.

import math, re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np

from . import _core
from .constant import ANGLE_TOLERANCE, FULL_MAX_N, RANDOM_STATES, RZ_MAX_MULTIPLE, TOLERANCE, VERIFY_MAX_N
from .pauli import Angle, AngleLike, Clifford, PauliRotation, Rotations, radians

Gate = tuple[str, tuple[int, ...]]   # name and qubits of a QASM gate, cx as (control, target), and rz with its angle

ONE = ("h", "x", "y", "z", "s", "sdg", "t", "tdg")
TWO = ("cx", "cz", "swap")

# Every gate as Pauli rotations on its qubits, up to a global phase.
ROTATIONS = {
    "t":   [("Z", 1)],
    "tdg": [("Z", 7)],
    "s":   [("Z", 2)],
    "sdg": [("Z", 6)],
    "z":   [("Z", 4)],
    "x":   [("X", 4)],
    "y":   [("Y", 4)],
    "h":   [("Z", 2), ("X", 2), ("Z", 2)],
    "cx":  [("ZI", 2), ("IX", 2), ("ZX", 6)],   # exp(i pi/4 (1 - Z)(1 - X))
    "cz":  [("ZI", 2), ("IZ", 2), ("ZZ", 6)],
}
ROTATIONS["swap"] = ROTATIONS["cx"] + [(p[::-1], k) for p, k in ROTATIONS["cx"]] + ROTATIONS["cx"]

# exp(-i k pi/8 Z) as gates, up to a global phase.
PHASE = {1: ["t"], 2: ["s"], 3: ["s", "t"], 4: ["z"], 5: ["z", "t"], 6: ["sdg"], 7: ["tdg"]}


def rz(theta: float) -> str:
    return f"rz({theta!r})"


def rz_angle(name: str) -> Optional[float]:
    m = re.fullmatch(r"rz\((.+)\)", name)
    return float(m[1]) if m else None


# The angle in (-pi, pi].
def wrap(theta: float) -> float:
    v = math.remainder(theta, 2 * math.pi)
    return v + 2 * math.pi if v <= -math.pi else v


# The rz angles of a circuit over free angles. A multiple of pi/4 is exact, a small multiple of a smaller angle
# shares its free angle, and any other angle is a free angle of its own.
class FreeAngles:
    def __init__(self, thetas: Iterable[float]):
        self.known: list[tuple[float, AngleLike]] = []   # |theta| and its angle, ascending
        free = []
        for v in sorted(abs(wrap(t)) for t in thetas):
            if self.known and v - self.known[-1][0] <= ANGLE_TOLERANCE:
                continue
            turns = v / (math.pi / 4)
            if abs(turns - round(turns)) <= ANGLE_TOLERANCE:
                self.known.append((v, round(turns) % 8))
                continue
            base = next(((u, m) for m in range(2, RZ_MAX_MULTIPLE + 1) for u in free if abs(u - v / m) <= ANGLE_TOLERANCE),
                        None)
            if base is None:
                free.append(v)
                base = (v, 1)
            self.known.append((v, Angle(0, (base,))))

    def form(self, theta: float) -> AngleLike:
        w = wrap(theta)
        a = next(a for v, a in self.known if abs(v - abs(w)) <= ANGLE_TOLERANCE)
        return -a % 8 if w < 0 else a


def read_gates(path: Union[str, Path]) -> tuple[int, list[Gate]]:
    text = re.sub(r"//.*", "", Path(path).read_text())
    offset = {}   # first qubit of every register
    n = 0
    gates = []
    for stmt in text.split(";"):
        stmt = stmt.strip()
        if not stmt or stmt.startswith(("OPENQASM", "include", "creg", "barrier")):
            continue

        m = re.fullmatch(r"qreg\s+(\w+)\s*\[(\d+)\]", stmt)
        if m:
            offset[m[1]] = n
            n += int(m[2])
            continue

        name, args = stmt.split(None, 1)
        qubits = tuple(offset[reg] + int(i) for reg, i in re.findall(r"(\w+)\s*\[(\d+)\]", args))
        if name == "id":
            continue
        if rz_angle(name) is not None:
            name = rz(rz_angle(name))
        elif name not in ONE + TWO:
            raise ValueError(f"{path}: unsupported gate '{name}'")
        gates.append((name, qubits))
    return n, gates


def write_gates(path: Union[str, Path], n: int, gates: list[Gate]):
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    lines += [f"{name} {','.join(f'q[{q}]' for q in qubits)};" for name, qubits in gates]
    Path(path).write_text("\n".join(lines) + "\n")


@dataclass
class Circuit:
    n: int
    rotations: Rotations = field(default_factory=list)   # in time order

    def __len__(self) -> int:
        return len(self.rotations)

    def __iter__(self):
        return iter(self.rotations)

    # c[i] is one rotation, and c[i:j] the subcircuit of those rotations.
    def __getitem__(self, key: Union[int, slice]) -> Union[PauliRotation, "Circuit"]:
        if isinstance(key, slice):
            return Circuit(self.n, self.rotations[key])
        return self.rotations[key]

    # a + b runs a, then b.
    def __add__(self, other: "Circuit") -> "Circuit":
        return Circuit(self.n, self.rotations + other.rotations)

    # ~c undoes c: the rotations in reverse order, each inverted.
    def __invert__(self) -> "Circuit":
        return Circuit(self.n, [~r for r in reversed(self.rotations)])

    @property
    def t_count(self) -> int:
        return sum(r.is_t for r in self.rotations)

    # qasm

    @staticmethod
    def from_gates(n: int, gates: list[Gate]) -> "Circuit":
        free = FreeAngles(rz_angle(name) for name, _ in gates if rz_angle(name) is not None)
        rotations = []
        for name, qubits in gates:
            theta = rz_angle(name)
            for letters, k in ROTATIONS[name] if theta is None else [("Z", free.form(theta))]:
                pauli = ["I"] * n
                for q, c in zip(qubits, letters):
                    pauli[q] = c
                rotations.append(PauliRotation("".join(pauli), k))
        return Circuit(n, rotations)

    @staticmethod
    def read_qasm(path: Union[str, Path]) -> "Circuit":
        n, gates = read_gates(path)
        return Circuit.from_gates(n, gates)

    # Every rotation is a basis change, a CNOT ladder onto its last qubit and a phase gate.
    def to_gates(self) -> list[Gate]:
        undo = {"sdg": "s", "h": "h", "cx": "cx"}
        gates = []
        for r in self.rotations:
            letters = r.pauli.letters
            support = [q for q, c in enumerate(letters) if c != "I"]
            if not support or r.angle == 0:
                continue

            pre = []
            for q in support:
                if letters[q] == "Y":
                    pre.append(("sdg", (q,)))   # Y = (H Sdg)^dag Z (H Sdg)
                if letters[q] != "Z":
                    pre.append(("h", (q,)))
            last = support[-1]
            pre += [("cx", (q, last)) for q in support[:-1]]

            gates += pre
            if isinstance(r.angle, Angle):
                gates.append((rz(radians(r.angle)), (last,)))
            else:
                gates += [(g, (last,)) for g in PHASE[r.angle]]
            gates += [(undo[name], qubits) for name, qubits in reversed(pre)]
        return gates

    def write_qasm(self, path: Union[str, Path]):
        write_gates(path, self.n, self.to_gates())

    # normal form

    # The rotations that are not Cliffords, then the Clifford rotations, with the same product.
    def t_first(self) -> tuple[Rotations, Rotations]:
        return _core.t_first(self.n, self.rotations)

    # simulation

    def simulate(self, states: np.ndarray) -> np.ndarray:
        n = self.n
        v = states.astype(complex).reshape([2] * n + [states.shape[1]])   # axis n - 1 - q is qubit q, then [state]
        for r in self.rotations:
            letters = r.pauli.letters

            # P = i^(number of Y) X^x Z^z, with Z applied first.
            pv = v.copy()
            for q, c in enumerate(letters):
                if c in "ZY":
                    pv[one(n, q)] *= -1
            flips = [n - 1 - q for q, c in enumerate(letters) if c in "XY"]
            if flips:
                pv = np.flip(pv, axis=flips)
            pv = 1j ** letters.count("Y") * pv

            theta = radians(r.angle) / 2
            v = np.cos(theta) * v - 1j * np.sin(theta) * pv   # exp(-i theta P)
        return np.ascontiguousarray(v).reshape(2 ** n, -1)

    def unitary(self) -> np.ndarray:
        return self.simulate(np.eye(2 ** self.n))

    def equivalent(self, other: "Circuit") -> str:
        status, states = test_states(self.n)
        return status if same(self.simulate(states), other.simulate(states)) else "FAIL"


# A gate list equal to out: the Clifford gates of the input, then one CNOT ladder per rotation.
def clifford_prefix(n: int, gates: list[Gate], out: Circuit) -> list[Gate]:
    prefix = [g for g in gates if g[0] not in ("t", "tdg") and rz_angle(g[0]) is None]
    undo = [~r for r in reversed(Circuit.from_gates(n, prefix).rotations)]   # C^-1 as rotations
    inverse = Clifford(n)   # C^-1, whose image of P is C P C^dag
    for r in undo:
        inverse.append(r)

    rest: Rotations = []
    for r in out.rotations + undo:
        if rest and rest[-1].pauli == r.pauli and not (rest[-1].angle + r.angle) % 8:
            rest.pop()
        else:
            rest.append(r)
    return prefix + Circuit(n, [inverse.apply(r) for r in rest]).to_gates()


# Gate-level simulation, the reference for verification.

SQ = np.sqrt(0.5)
MATRIX = {"h": np.array([[SQ, SQ], [SQ, -SQ]]), "x": np.array([[0, 1], [1, 0]]), "y": np.array([[0, -1j], [1j, 0]])}
DIAG = {"z": -1, "s": 1j, "sdg": -1j, "t": np.exp(0.25j * np.pi), "tdg": np.exp(-0.25j * np.pi)}


# The index of the amplitudes with these qubits 1.
def one(n: int, *qubits: int) -> tuple:
    idx = [slice(None)] * (n + 1)
    for q in qubits:
        idx[n - 1 - q] = 1
    return tuple(idx)


def simulate_gates(n: int, gates: list[Gate], states: np.ndarray) -> np.ndarray:
    v = states.astype(complex).reshape([2] * n + [states.shape[1]])   # axis n - 1 - q is qubit q, then [state]
    for name, qubits in gates:
        a = qubits[0]
        axis = n - 1 - a
        theta = rz_angle(name)
        if theta is not None:
            v[one(n, a)] *= np.exp(1j * theta)   # rz up to the global phase exp(-i theta/2)
        elif name in DIAG:
            v[one(n, a)] *= DIAG[name]
        elif name in MATRIX:
            v = np.moveaxis(np.tensordot(MATRIX[name], v, axes=([1], [axis])), 0, axis)
        elif name == "cz":
            v[one(n, a, qubits[1])] *= -1
        elif name == "cx":
            target = n - 1 - qubits[1]
            sub = v[one(n, a)]   # a view without the control axis
            v[one(n, a)] = np.flip(sub, axis=target - (target > axis)).copy()
        elif name == "swap":
            v = np.swapaxes(v, axis, n - 1 - qubits[1])
    return np.ascontiguousarray(v).reshape(2 ** n, -1)


def test_states(n: int, seed: int = 0) -> tuple[str, np.ndarray]:
    if n <= FULL_MAX_N:
        return "PASS-full", np.eye(2 ** n)
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(2 ** n, RANDOM_STATES)) + 1j * rng.normal(size=(2 ** n, RANDOM_STATES))
    return "PASS-random", states / np.linalg.norm(states, axis=0)


# Whether the columns agree up to one global phase.
def same(A: np.ndarray, B: np.ndarray, tol: float = TOLERANCE) -> bool:
    i = np.unravel_index(np.argmax(np.abs(A)), A.shape)
    phase = B[i] / A[i]
    return bool(abs(abs(phase) - 1) < tol and np.abs(A * phase - B).max() < tol)


# Two gate lists compared by simulation, up to VERIFY_MAX_N qubits.
def compare(n: int, a: list[Gate], b: list[Gate]) -> str:
    if n > VERIFY_MAX_N:
        return "NOT RUN"
    status, states = test_states(n)
    return status if same(simulate_gates(n, a, states), simulate_gates(n, b, states)) else "FAIL"
