# Benchmark circuits

72 TEKO circuits: one T gate per qubit hidden behind identities, so the optimal T-count is
the number of qubits.

| folder | count | description |
|---|---|---|
| `teko/id0/` | 24 | identities inside one block of commuting rotations |
| `teko/id1/` | 24 | identities across one block |
| `teko/idplus/` | 24 | identities across several blocks |

Every folder has six circuits on each of 4, 6, 8 and 10 qubits. `certs.json` holds the
input T-count `t_in` and the optimal T-count `t_ref` of every circuit. `python teko.py`
writes the three folders again, byte for byte, and `--qubits`, `--samples` and `--classes`
choose others.
