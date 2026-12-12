# python -m gto input.qasm output.qasm

import argparse, time
from pathlib import Path

from . import circuit
from .constant import RESTARTS, SEED
from .optimize import optimize
from .pcdc import ORACLES


def main():
    p = argparse.ArgumentParser(prog="gto", description="global T optimization of a Clifford+T circuit")
    p.add_argument("input", type=Path, help="OpenQASM 2.0 file")
    p.add_argument("output", type=Path, help="optimized OpenQASM 2.0 file")
    p.add_argument("--oracle", default="pcdc", choices=list(ORACLES), help="test that certifies a swap of blocks")
    p.add_argument("--max-iters", type=int, help="iterations of one search at most")
    p.add_argument("--restarts", type=int, default=RESTARTS, help="searches from consecutive seeds")
    p.add_argument("--seed", type=int, default=SEED, help="first random seed")
    a = p.parse_args()

    n, gates = circuit.read_gates(a.input)
    c = circuit.Circuit.from_gates(n, gates)
    t0 = time.time()
    out, trace = optimize(c, oracle=a.oracle, max_iters=a.max_iters, seed=a.seed, restarts=a.restarts)
    sec = time.time() - t0

    written = circuit.clifford_prefix(n, gates, out)
    verify = circuit.compare(n, gates, written)
    if verify == "FAIL":
        raise SystemExit(f"{a.input}: the output differs from the input")
    circuit.write_gates(a.output, n, written)
    print(f"T-count {c.t_count} to {out.t_count} in {len(trace)} iterations and {sec:.1f} s, verification {verify}")


if __name__ == "__main__":
    main()
