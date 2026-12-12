# python -m unittest discover -s tests -v

import itertools, random, unittest

import teko
from gto import Circuit, PauliRotation, circuit, mcr, optimize, pcdc, resynthesize


def rot(letters: str, k: int = 1) -> PauliRotation:
    return PauliRotation(letters, k)


class Teko(unittest.TestCase):
    def test_identities(self):
        rng = random.Random(8)
        for n in (4, 6, 8):
            identity = Circuit(n).unitary()
            t = teko.Teko(n, rng)
            parity = t.parity_identity(teko.parity_table(n))
            commutator = t.commutator_identity(teko.commutator_table(n // 2))
            pattern = t.commutator_identity(teko.COMMUTATOR_2)
            for block in (parity, commutator, pattern, t.merge_identity()):
                self.assertTrue(circuit.same(identity, block.unitary()))

    # Every pair of rotations anticommutes and no two of each block form an MCR pattern, yet the blocks commute.
    def test_commutator_tables(self):
        self.assertEqual(mcr([rot(s) for s in teko.COMMUTATOR_2.U], [rot(s) for s in teko.COMMUTATOR_2.V]), ("YES", 1))
        for k in (3, 4, 5):
            table = teko.commutator_table(k)
            U = [rot(s) for s in table.U]
            V = [rot(s) for s in table.V]
            self.assertFalse(any(u.commutes(v) for u in U for v in V))
            for X, Y in ((U, V), (V, U)):
                for i, j in itertools.combinations(range(len(X)), 2):
                    for a, b in itertools.permutations(range(len(Y)), 2):
                        self.assertEqual(mcr([X[i], X[j]], [Y[a], Y[b]])[0], "NO")
            self.assertEqual(pcdc(U, V), ("YES", 1))

    # No block of a commutator table loses T gates on its own, so only a swap of the blocks removes them.
    def test_commutator_blocks(self):
        for k in range(2, teko.COMMUTATOR_QUBITS // 2 + 1):
            table = teko.commutator_table(k)
            for block in (table.U, table.V):
                self.assertEqual(sum(r.is_t for r in resynthesize([rot(s) for s in block])), len(block))

    def test_generators(self):
        for recipe, generate in teko.GENERATORS.items():
            t = generate(6, random.Random(recipe))
            self.assertEqual(t.seed.t_count, t.t_ref)
            self.assertGreater(t.circuit.t_count, 10 * t.t_ref)
            self.assertEqual(t.circuit.equivalent(t.seed), "PASS-full", recipe)

    # The search reaches the optimum of an input with identities across blocks, which the MCR patterns alone do not.
    def test_search(self):
        t = teko.generate_id1(6, random.Random("id1 6 0"))
        self.assertEqual(optimize(t.circuit)[0].t_count, t.t_ref)
        self.assertGreater(optimize(t.circuit, oracle="mcr")[0].t_count, t.t_ref)


if __name__ == "__main__":
    unittest.main()
