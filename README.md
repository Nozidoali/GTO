<p align="center">
  <img src="docs/logo.svg" width="128" height="128" alt="GTO logo">
</p>

<h1 align="center">GTO</h1>

<p align="center"><b>A <i>global</i> T-count optimizer for Clifford+T circuits.</b></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2626d9.svg" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-d92626.svg" alt="python 3.9+">
  <img src="https://img.shields.io/badge/C%2B%2B-17-26bf40.svg" alt="C++17">
</p>

GTO turns an OpenQASM 2.0 circuit into an equivalent one with fewer **T gates**. It writes
the circuit as Pauli rotations, reorders blocks of rotations that commute as blocks, and
resynthesizes the rotations that the reordering brings together. Every output is checked
against its input by simulation, up to 20 qubits.

## Quickstart

```bash
pip install -e .
OMP_NUM_THREADS=1 python -m unittest discover -s tests
python -m gto benchmarks/teko/idplus/product_n4_s0.qasm optimized.qasm
```

The build needs a C++17 compiler with OpenMP. The command writes the optimized circuit and
prints the T-count before and after. `--max-iters 1` stops after one iteration, and
`--restarts` and `--seed` choose the searches.

As a library:

```python
from gto import Circuit, PauliRotation, optimize, pcdc

circuit = Circuit.read_qasm("input.qasm")
optimized, trace = optimize(circuit)   # trace holds the T-count of every iteration
optimized.write_qasm("optimized.qasm")

U = [PauliRotation(p, 1) for p in ("ZII", "ZIZ", "IZI", "IZZ")]   # angles in units of pi/4
V = [PauliRotation(p, 1) for p in ("XII", "-XIZ", "XXI", "-XXZ")]
pcdc(U, V)   # ('YES', 2): the two blocks commute, so they may swap
```

An input has at most 64 qubits and the gates `id h x y z s sdg t tdg cx cz swap` and `rz`.
An `rz` angle that is no multiple of pi/4 stays a free angle, and the T-count then counts
the rotations that are not Clifford.

## TEKO

TEKO is a benchmark of circuits whose optimal T-count is known. A circuit starts as one T
gate on every qubit, which no circuit with the same unitary can beat, and hides them behind
identities, so an optimizer is at the optimum exactly when it gets back to the number of
qubits. The identities sit inside one block of commuting rotations in `id0`, across one
block in `id1`, and across several blocks in `idplus`.

`benchmarks/teko/` holds 72 circuits on 4 to 10 qubits with 252 to 674 T gates each. GTO
reaches the optimum on all of them. `python teko.py` writes them again, and `--qubits`,
`--samples` and `--classes` choose others; see `benchmarks/README.md`.

## Citation

If you use GTO in your research, please cite:

```bibtex
@article{wang2026gto,
  title   = {Exploiting Pauli Commutation Don't-Cares for Global Clifford+T Optimization},
  author  = {Wang, Hanyu and Cong, Jason},
  journal = {arXiv preprint arXiv:2612.06602},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.06602}
}
```

## License

MIT
