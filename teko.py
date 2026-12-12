# TEKO inputs: one T gate on every qubit, an optimal T-count by stabilizer nullity, hidden behind identities.
# python teko.py writes benchmarks/teko, one directory per class with the QASM inputs and certs.json.

import argparse, json, random
from pathlib import Path
from typing import NamedTuple

from gto import Circuit, Pauli, PauliRotation, random_clifford

MODEL = "exact Clifford+T with stabilizer ancillas and Pauli measurements (stabilizer nullity)"

OUT = Path(__file__).resolve().parent / "benchmarks" / "teko"

TEKO_QUBITS = [4, 6, 8, 10]
TEKO_SAMPLES = 6          # inputs per class and qubit count
PARITY_QUBITS = 4         # width of the parity table
COMMUTATOR_QUBITS = 8     # widest commutator table, since a wider block resynthesizes to fewer T gates on its own
FRAME_GATES = 1           # Clifford rotations of the frame of an identity, times n^2

# identities of each kind in one TEKO input
ID0_MERGES = 32
ID0_PARITIES = 16
ID1_MERGES = 32
ID1_PARITIES = 8
ID1_COMMUTATORS = 8
IDPLUS_MERGES = 32
IDPLUS_PARITIES = 8
IDPLUS_COMMUTATORS = 16


# parity identities

# All 2^k - 1 nonzero Z parities of k qubits, an identity once k is at least 4.
def parity_table(k: int) -> list[str]:
    table = []
    for mask in range(1, 1 << k):
        letters = ["Z" if mask >> q & 1 else "I" for q in range(k)]
        table.append("".join(letters))
    return table


# commutator identities

# Blocks U and V of commuting rotations with U V = V U, so U V U^-1 V^-1 is the identity.
class Commutator(NamedTuple):
    U: list[str]
    V: list[str]


# The MCR: A and B commute, C anticommutes with both and D = -ABC, so {A, B} and {C, D} commute as blocks.
COMMUTATOR_2 = Commutator(
    U=["ZI", "IZ"],
    V=["XX", "YY"],
)

# A commutator on 2k qubits. Every rotation of U anticommutes with every rotation of V and no MCR pattern applies,
# so only the PCDC criterion can swap the blocks.
def commutator_table(k: int) -> Commutator:
    if k < 3:
        return COMMUTATOR_2   # the chain needs two product qubits, so below six qubits the MCR takes its place

    n = 2 * k

    U = []
    for m in range(1 << k):
        x = [m >> i & 1 for i in range(k)]   # x_1 to x_k
        letters = ["I"] * n
        letters[0] = "Z"
        for i in range(k):
            if x[i]:
                letters[1 + i] = "Z"
        for i in range(k - 1):
            if x[i] and x[i + 1]:
                letters[k + 1 + i] = "Z"
        U.append("".join(letters))

    V = []
    for m in range(4):
        letters = ["I"] * n
        letters[0] = "X"
        for i in range(2):
            if m >> i & 1:
                letters[k + 1 + i] = "Z"
        V.append("".join(letters))

    return Commutator(U, V)


# Every commutator table that fits on n qubits: the MCR pattern, then the chains on 6 and more qubits.
def commutator_tables(n: int) -> list[Commutator]:
    return [commutator_table(k) for k in range(2, min(n, COMMUTATOR_QUBITS) // 2 + 1)]


# One input under construction. It starts as one T gate on every qubit, and every operation keeps its unitary.
class Teko:
    def __init__(self, n: int, rng: random.Random):
        self.n = n
        self.rng = rng
        self.seed = Circuit(n, [PauliRotation(Pauli.Z(n, q), 1) for q in range(n)])
        self.t_ref = n
        self.circuit = self.seed[:]
        self.cuts = [0, len(self.seed)]   # the positions between the seed and the identities, where an identity may go

    # identities

    # The strings on distinct random qubits of the circuit, as rotations by the angle.
    def place(self, strings: list[str], angle: int) -> Circuit:
        qubits = self.rng.sample(range(self.n), len(strings[0]))

        block = []
        for s in strings:
            letters = ["I"] * self.n
            for q, c in zip(qubits, s):
                letters[q] = c
            block.append(PauliRotation("".join(letters), angle))
        return Circuit(self.n, block)

    # A T rotation and its inverse about one axis.
    def merge_identity(self) -> Circuit:
        t = self.place(["Z"], self.rng.choice((1, 7)))
        sequence = t + ~t

        clifford = random_clifford(self.n, FRAME_GATES * self.n * self.n, self.rng)
        return Circuit(self.n, [clifford.apply(r) for r in sequence])

    def parity_identity(self, table: list[str]) -> Circuit:
        angle = self.rng.choice((1, 7))   # every rotation a T, or every rotation a T^dag
        block = self.place(table, angle)

        clifford = random_clifford(self.n, FRAME_GATES * self.n * self.n, self.rng)
        rotations = [clifford.apply(r) for r in block]
        self.rng.shuffle(rotations)   # the rotations commute, so their order is free
        return Circuit(self.n, rotations)

    def commutator_identity(self, table: Commutator) -> Circuit:
        block = self.place(table.U + table.V, 1)
        U = block[:len(table.U)]
        V = block[len(table.U):]

        sequence = U + V + ~U + ~V

        clifford = random_clifford(self.n, FRAME_GATES * self.n * self.n, self.rng)
        return Circuit(self.n, [clifford.apply(r) for r in sequence])

    # operations

    # The block at a random position between the seed and the identities, so that it splits none of them.
    def insert(self, block: Circuit):
        at = self.rng.choice(self.cuts)
        self.circuit = self.circuit[:at] + block + self.circuit[at:]
        self.cuts = sorted([c if c <= at else c + len(block) for c in self.cuts] + [at + len(block)])

    # Merge identities about distinct axes in front of the circuit, so that none splits another.
    def prepend_merges(self, count: int):
        axes = set()
        merges = self.circuit[:0]
        while len(axes) < count:
            block = self.merge_identity()
            axis = (block[0].pauli.x, block[0].pauli.z)
            if axis not in axes:
                axes.add(axis)
                merges = merges + block
        self.circuit = merges + self.circuit

    # Slides random rotations past the rotations they commute with, which splits the identities.
    def mix(self):
        self.cuts = list(range(len(self.circuit) + 1))
        rotations = self.circuit.rotations
        for _ in range(len(rotations)):
            i = self.rng.randrange(len(rotations))
            step = self.rng.choice((1, -1))

            # reach is how far the rotation can slide before it meets one it does not commute with
            reach = 0
            while True:
                j = i + step * (reach + 1)
                if j < 0 or j >= len(rotations) or not rotations[i].commutes(rotations[j]):
                    break
                reach += 1

            if reach:
                j = i + step * self.rng.randint(1, reach)
                rotations.insert(j, rotations.pop(i))

    # output

    # The status of the comparison of the file read back with the seed.
    def write_qasm(self, path: Path) -> str:
        self.circuit.write_qasm(path)
        return Circuit.read_qasm(path).equivalent(self.seed)

    def cert(self) -> dict:
        return {"n": self.n, "t_in": self.circuit.t_count, "t_ref": self.t_ref, "model": MODEL}


# classes

# Identities inside one block: parity identities, then merge identities.
def generate_id0(n: int, rng: random.Random) -> Teko:
    parity = parity_table(PARITY_QUBITS)

    t = Teko(n, rng)
    for _ in range(ID0_PARITIES):
        t.insert(t.parity_identity(parity))
    t.prepend_merges(ID0_MERGES)
    return t


# Identities across one block: parity, commutator and merge identities.
def generate_id1(n: int, rng: random.Random) -> Teko:
    parity = parity_table(PARITY_QUBITS)
    commutators = commutator_tables(n)

    t = Teko(n, rng)
    for _ in range(ID1_PARITIES):
        t.insert(t.parity_identity(parity))
    for _ in range(ID1_COMMUTATORS):
        t.insert(t.commutator_identity(rng.choice(commutators)))
    t.prepend_merges(ID1_MERGES)
    return t


# Identities across several blocks: as id1, with mixing after every commutator identity.
def generate_idplus(n: int, rng: random.Random) -> Teko:
    parity = parity_table(PARITY_QUBITS)
    commutators = commutator_tables(n)

    t = Teko(n, rng)
    for _ in range(IDPLUS_PARITIES):
        t.insert(t.parity_identity(parity))
    for _ in range(IDPLUS_COMMUTATORS):
        t.insert(t.commutator_identity(rng.choice(commutators)))
        t.mix()
    t.prepend_merges(IDPLUS_MERGES)
    return t


GENERATORS = {
    "id0": generate_id0,
    "id1": generate_id1,
    "idplus": generate_idplus,
}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="TEKO inputs with known optimal T-counts")
    p.add_argument("--out", type=Path, default=OUT, help="output directory")
    p.add_argument("--qubits", type=int, nargs="+", default=TEKO_QUBITS, help="qubit counts, from 4 on")
    p.add_argument("--samples", type=int, default=TEKO_SAMPLES, help="inputs per class and qubit count")
    p.add_argument("--classes", nargs="+", default=list(GENERATORS), choices=list(GENERATORS))
    a = p.parse_args()

    for recipe in a.classes:
        d = a.out / recipe
        d.mkdir(parents=True, exist_ok=True)

        certs = {}
        for n in a.qubits:
            for sample in range(a.samples):
                name = f"product_n{n}_s{sample}"
                teko = GENERATORS[recipe](n, random.Random(f"{recipe} {n} {sample}"))

                status = teko.write_qasm(d / f"{name}.qasm")
                if status == "FAIL":
                    raise SystemExit(f"{recipe}/{name}: the input differs from its seed")

                cert = {"sample": sample, "recipe": recipe, **teko.cert()}
                certs[name] = cert
                print(f"{recipe:7s} {name:18s} T_in {cert['t_in']:5d}  T_ref {cert['t_ref']:3d}  {status}", flush=True)

        json.dump(certs, open(d / "certs.json", "w"), indent=1)
