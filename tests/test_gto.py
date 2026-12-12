# python -m unittest discover -s tests -v

import os, random, tempfile, unittest

import numpy as np

from gto import Angle, Circuit, Pauli, PauliRotation, Rotations, circuit, gains, mcr, merge, optimize, pcdc, resynthesize
from gto import commute
from gto.circuit import Gate
from gto.optimize import folded, shuffled


def rot(letters: str, k: int = 1) -> PauliRotation:
    return PauliRotation(letters, k)


def t_count(rotations: Rotations) -> int:
    return sum(r.is_t for r in rotations)


def matrix(n: int, rotations: Rotations) -> np.ndarray:
    return Circuit(n, rotations).unitary()


# The matrix of a Pauli with its phase, from exp(-i pi/2 P) = -i P.
def dense(p: Pauli) -> np.ndarray:
    return 1j ** p.phase * 1j * matrix(p.n, [PauliRotation(abs(p), 4)])


def random_rotation(rng: random.Random, n: int, angles=range(1, 8)) -> PauliRotation:
    while True:
        letters = "".join(rng.choice("IXYZ") for _ in range(n))
        if letters.strip("I"):
            return PauliRotation(letters, rng.choice(angles))


# Pairwise commuting rotations.
def random_block(rng: random.Random, n: int, size: int, angles=range(1, 8)) -> Rotations:
    block = []
    while len(block) < size:
        r = random_rotation(rng, n, angles)
        if all(r.commutes(q) for q in block):
            block.append(r)
    return block


def random_gates(rng: random.Random, n: int, size: int, rz: bool = False) -> list[Gate]:
    names = circuit.ONE + circuit.TWO + ("t", "tdg", "cx", "h")
    if rz:
        names += tuple(circuit.rz(theta) for theta in (0.3, -0.3, 0.6, 0.71, np.pi / 2))
    gates = []
    for _ in range(size):
        name = rng.choice(names)
        gates.append((name, tuple(rng.sample(range(n), 2 if name in circuit.TWO else 1))))
    return gates


class Paulis(unittest.TestCase):
    def test_products(self):
        rng = random.Random(7)
        for _ in range(40):
            n = rng.randint(1, 3)
            a = random_rotation(rng, n, angles=(2, 4, 6))
            b = random_rotation(rng, n)
            A, B = dense(a.pauli), dense(b.pauli)
            self.assertTrue(np.allclose(dense(a.pauli * b.pauli), A @ B))
            self.assertEqual(a.commutes(b), np.allclose(A @ B, B @ A))
            self.assertTrue(circuit.same(matrix(n, [a, b]), matrix(n, [b.before(a), a])))

    def test_signs(self):
        self.assertEqual(Pauli("XZ") * Pauli("ZX"), Pauli("YY"))
        self.assertEqual(Pauli("Y") * Pauli("X"), -(Pauli("X") * Pauli("Y")))
        self.assertEqual(rot("-ZI"), rot("ZI", 7))
        self.assertEqual(~rot("XZ"), rot("-XZ"))
        self.assertTrue(circuit.same(matrix(2, []), matrix(2, [rot("XY", 3), ~rot("XY", 3)])))


class Circuits(unittest.TestCase):
    # The rotations of a gate list, their gates and their T-first form all equal the gates, which are simulated directly.
    def test_gates(self):
        rng = random.Random(0)
        for trial in range(40):
            n = rng.randint(2, 5)
            gates = random_gates(rng, n, 60, rz=trial % 2 == 1)
            reference = circuit.simulate_gates(n, gates, np.eye(2 ** n))

            c = Circuit.from_gates(n, gates)
            self.assertTrue(circuit.same(reference, c.unitary()))
            self.assertTrue(circuit.same(reference, circuit.simulate_gates(n, c.to_gates(), np.eye(2 ** n))))

            ts, cliffords = c.t_first()
            self.assertEqual((t_count(ts), t_count(cliffords)), (c.t_count, 0))
            self.assertTrue(circuit.same(reference, matrix(n, ts + cliffords)))

    def test_qasm(self):
        rng = random.Random(6)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.qasm")
            for _ in range(10):
                n = rng.randint(2, 5)
                c = Circuit.from_gates(n, random_gates(rng, n, 40))
                c.write_qasm(path)
                back = Circuit.read_qasm(path)
                self.assertEqual((back.n, back.t_count), (n, c.t_count))
                self.assertEqual(c.equivalent(back), "PASS-full")

    def test_free_angles(self):
        free = circuit.FreeAngles([0.23, -0.23, 0.115, np.pi / 4, -np.pi / 4])
        self.assertEqual(free.form(0.115), Angle(0, ((0.115, 1),)))
        self.assertEqual(free.form(-0.23), Angle(0, ((0.115, -2),)))   # twice a smaller one shares its free angle
        self.assertEqual(free.form(-np.pi / 4), 7)

    def test_a_wrong_circuit_fails(self):
        for n in (2, 8):
            c = Circuit(n, [rot("X" + "I" * (n - 1), 2), rot("Z" * n)])
            self.assertEqual(c.equivalent(c + Circuit(n, [rot("I" * (n - 1) + "Z", 2)])), "FAIL")
            self.assertTrue(c.equivalent(c[:]).startswith("PASS"))


class Criterion(unittest.TestCase):
    def check(self, n: int, U: Rotations, V: Rotations) -> tuple[bool, int]:   # the criterion against the dense commutator
        expected = bool(np.allclose(matrix(n, U + V), matrix(n, V + U), atol=1e-9))
        answer, rho = pcdc(U, V)
        self.assertEqual(answer, "YES" if expected else "NO", (U, V))
        return expected, rho

    def test_named_pairs(self):
        block = lambda *axes: [rot(a) for a in axes]

        # the MCR pair, and the same axes with one sign flipped
        self.assertTrue(self.check(2, block("ZI", "IZ"), block("XX", "YY"))[0])
        self.assertFalse(self.check(2, block("ZI", "IZ"), block("XX", "-YY"))[0])
        self.assertEqual(mcr(block("ZI", "IZ"), block("XX", "YY"))[0], "YES")
        self.assertEqual(mcr(block("ZI", "IZ"), block("XX", "-YY"))[0], "NO")
        self.assertEqual(commute(block("ZI", "IZ"), block("XX", "YY"))[0], "NO")

        # four rotations against four of rank two, outside the MCR pattern
        U, V = block("ZII", "ZIZ", "IZI", "IZZ"), block("XII", "-XIZ", "XXI", "-XXZ")
        self.assertEqual(self.check(3, U, V), (True, 2))
        self.assertEqual(mcr(U, V)[0], "NO")

    # Eight rotations against four on six qubits commute with rank one, though every pair of rotations anticommutes.
    def test_commutator_pair(self):
        z = lambda bits: "".join("Z" if b else "I" for b in bits)
        U = [rot("Z" + z([a, b, c, a & b, b & c])) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
        V = [rot("XIII" + z([d, e])) for d in (0, 1) for e in (0, 1)]
        self.assertEqual(self.check(6, U, V), (True, 1))
        self.assertFalse(any(u.commutes(v) for u in U for v in V))
        self.assertEqual(mcr(U, V)[0], "NO")

    def test_random_pairs(self):
        rng = random.Random(2)
        yes = 0
        for _ in range(1500):
            n = rng.randint(2, 4)
            yes += self.check(n, random_block(rng, n, rng.randint(1, 4)), random_block(rng, n, rng.randint(1, 4)))[0]
        self.assertGreater(yes, 50)

    # V takes its axes from the group of U times one Pauli, which makes commuting pairs of rank above zero frequent.
    def test_structured_pairs(self):
        rng = random.Random(3)
        yes = 0
        for _ in range(1200):
            n = rng.randint(3, 5)
            U = random_block(rng, n, rng.randint(2, 5))
            x = random_rotation(rng, n).pauli
            V = []
            for _ in range(rng.randint(2, 5)):
                p = x
                for q in rng.sample(U, rng.randint(0, len(U))):
                    p = p * q.pauli
                if p.phase % 2 or not p.letters.strip("I"):
                    continue
                r = PauliRotation(p, rng.randrange(1, 8))
                if all(r.commutes(q) for q in V):
                    V.append(r)
            if V:
                expected, rho = self.check(n, U, V)
                yes += expected and rho > 0
        self.assertGreater(yes, 10)

    # The criterion with free angles holds for every value of them, so it agrees with dense matrices at generic values.
    def test_free_angles(self):
        rng = random.Random(12)
        values = [rng.uniform(0.1, 1.5) for _ in range(3)]
        angles = list(range(1, 8)) + [Angle(rng.randrange(8), ((rng.choice(values), rng.choice((1, -1, 2))),)) for _ in range(12)]
        yes = 0
        for _ in range(600):
            n = rng.randint(2, 4)
            yes += self.check(n, random_block(rng, n, rng.randint(1, 4), angles), random_block(rng, n, rng.randint(1, 4), angles))[0]
        self.assertGreater(yes, 30)


class Resynthesis(unittest.TestCase):
    def test_exact(self):
        rng = random.Random(4)
        fewer = 0
        for trial in range(80):
            n = rng.randint(2, 7)
            block = random_block(rng, n, rng.randint(1, 40), angles=(1, 7))
            out = resynthesize(block, todd=trial % 4 != 0)
            self.assertTrue(circuit.same(matrix(n, block), matrix(n, out)))
            self.assertLessEqual(t_count(out), t_count(merge(block)))
            fewer += t_count(out) < t_count(merge(block))
        self.assertGreater(fewer, 0)

    def test_identities(self):
        # The 15 nonzero Z parities of four qubits multiply to the identity, which merging keeps and resynthesis removes.
        block = [rot("".join("Z" if a >> q & 1 else "I" for q in range(4))) for a in range(1, 16)]
        self.assertEqual(t_count(merge(block)), 15)
        self.assertEqual(t_count(resynthesize(block)), 0)

        ccz = [rot(s) for s in ("ZII", "IZI", "IIZ", "-ZZI", "-ZIZ", "-IZZ", "ZZZ")]   # CCZ needs seven T gates
        self.assertEqual(t_count(resynthesize(ccz)), 7)


class Search(unittest.TestCase):
    def search(self, c: Circuit, **kw) -> int:
        out, trace = optimize(c, **kw)
        self.assertEqual(c.equivalent(out), "PASS-full")
        self.assertEqual(out.t_count, min([c.t_count] + trace))
        return out.t_count

    def test_motivating_example(self):
        # f1, the XX + YY block and the inverse of f1 hold six T gates, and two once f1 passes the block by MCR.
        c = Circuit(2, [rot(a) for a in ("ZI", "IZ", "XX", "YY", "-ZI", "-IZ")])
        self.assertEqual(self.search(c), 2)
        self.assertEqual(self.search(c, oracle="mcr"), 2)
        self.assertEqual(self.search(c, oracle="commute"), 6)
        self.assertEqual(self.search(c, todd=False), 2)

    def test_edges(self):
        # Two rotations about one axis apart, and the 15 parities of four qubits with their gain of 15.
        self.assertIn(([0, 2], 2), gains([rot("ZZI"), rot("IIX"), rot("-ZZI")]))
        block = [rot("".join("Z" if a >> q & 1 else "I" for q in range(4))) for a in range(1, 16)]
        self.assertIn((list(range(15)), 15), gains(block))

    # Folding and shuffling keep the circuit.
    def test_fold_and_shuffle(self):
        self.assertEqual(folded([rot("ZZI"), rot("IIX"), rot("-ZZI")]), [rot("IIX")])
        self.assertEqual(t_count(folded([rot("ZZI"), rot("XII"), rot("ZZI")])), 3)
        rng = random.Random(9)
        changed = 0
        for _ in range(20):
            n = rng.randint(2, 5)
            c = Circuit.from_gates(n, random_gates(rng, n, 120))
            seq, cliffords = c.t_first()
            self.assertEqual(c.equivalent(Circuit(n, folded(seq) + cliffords)), "PASS-full")
            out = shuffled(seq, rng)
            self.assertEqual(c.equivalent(Circuit(n, out + cliffords)), "PASS-full")
            changed += out != seq
        self.assertGreater(changed, 0)

    # The search keeps random circuits under every oracle, and so does its output written as gates.
    def test_random_circuits(self):
        rng = random.Random(5)
        for trial in range(30):
            n = rng.randint(2, 5)
            gates = random_gates(rng, n, 120, rz=trial % 3 == 2)
            c = Circuit.from_gates(n, gates)
            out, _ = optimize(c, oracle=("pcdc", "mcr", "commute")[trial % 3], restarts=2)
            self.assertLessEqual(out.t_count, c.t_count)
            self.assertEqual(c.equivalent(out), "PASS-full")
            self.assertEqual(circuit.compare(n, gates, circuit.clifford_prefix(n, gates, out)), "PASS-full")


if __name__ == "__main__":
    unittest.main()
