# The search: reorder by the gain hypergraph, resynthesize the blocks, repeat.

import random, time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from ._core import folded   # merges rotations about one axis across commuting ones
from .circuit import Circuit
from .constant import PATIENCE, RESTARTS, SEED, WINDOW
from .hypergraph import climb
from .pauli import PauliRotation, Rotations, split
from .resynth import resynthesize


# Resynthesizes every run of commuting rotations and moves its Clifford part to the end. Gives the T rotations and
# the Clifford rotations after them.
def blocks(rotations: Rotations, todd: bool) -> tuple[Rotations, Rotations]:
    seq = list(rotations)
    ts, tail = [], []
    lo = 0
    while lo < len(seq):
        hi = lo + 1
        while hi < len(seq) and all(seq[hi].commutes(q) for q in seq[lo:hi]):
            hi += 1

        odd, cliffords = split(resynthesize(seq[lo:hi], todd))
        for c in cliffords:
            for t in range(hi, len(seq)):
                if not seq[t].commutes(c):
                    seq[t] = seq[t].before(c)
        tail = cliffords + tail
        ts += odd
        lo = hi
    return ts, tail


# A random order of the rotations that keeps every anticommuting pair in order, and so the circuit.
def shuffled(rotations: Rotations, rng: random.Random) -> Rotations:
    # the highest layer from h down that r does not commute with, or -1
    def blocking(r: PauliRotation, layers: list[Rotations], h: int) -> int:
        while h >= 0 and all(r.commutes(q) for q in layers[h]):
            h -= 1
        return h

    m = len(rotations)
    latest, back = [0] * m, []   # the latest layer of every rotation counted from the end, and those layers
    for i in range(m - 1, -1, -1):
        latest[i] = blocking(rotations[i], back, len(back) - 1) + 1
        if latest[i] == len(back):
            back.append([])
        back[latest[i]].append(rotations[i])

    layers: list[Rotations] = [[] for _ in back]
    layer, top = [0] * m, -1   # the layer of every rotation, and the highest one that holds a rotation
    for i, r in enumerate(rotations):
        layer[i] = rng.randint(blocking(r, layers, top) + 1, len(back) - 1 - latest[i])
        layers[layer[i]].append(r)
        top = max(top, layer[i])
    return [rotations[i] for i in sorted(range(m), key=lambda i: (layer[i], i))]


# One search from a seed: the optimized circuit and the T-count of every iteration. An iteration folds, shuffles,
# reorders and resynthesizes, and is kept when it has no more T rotations.
def search(circuit: Circuit, oracle: str, todd: bool, max_iters: Optional[int], patience: int, seed: int,
           log: Optional[str] = None) -> tuple[Circuit, list[int]]:
    t0 = time.time()
    seq, cliffords = circuit.t_first()
    rng = random.Random(seed)
    trace = []
    stale = 0   # iterations in a row without improvement
    while stale < patience and (max_iters is None or len(trace) < max_iters):
        start, moved = Circuit(circuit.n, folded(seq)).t_first()
        if trace:
            start = shuffled(start, rng)
        start = climb(start, oracle, todd, rng.randrange(1, 1 << 62), len(trace) * WINDOW // 2)
        ts, tail = blocks(start, todd)
        trace.append(len(ts))
        if log is not None:
            print(f"{log} seed {seed} iteration {len(trace)}: T {len(ts)}, {time.time() - t0:.0f} s", flush=True)

        stale = stale + 1 if len(ts) >= len(seq) else 0
        if len(ts) <= len(seq):
            seq = ts
            cliffords = tail + moved + cliffords
    return Circuit(circuit.n, seq + cliffords), trace


# The best of the searches from the seeds seed to seed + restarts - 1, with its trace.
def optimize(circuit: Circuit, oracle: str = "pcdc", todd: bool = True, max_iters: Optional[int] = None,
             patience: int = PATIENCE, seed: int = SEED, restarts: int = RESTARTS,
             log: Optional[str] = None) -> tuple[Circuit, list[int]]:
    seeds = range(seed, seed + restarts)
    with ThreadPoolExecutor(len(seeds)) as pool:
        runs = list(pool.map(lambda s: search(circuit, oracle, todd, max_iters, patience, s, log), seeds))
    return min(runs, key=lambda run: run[0].t_count)
