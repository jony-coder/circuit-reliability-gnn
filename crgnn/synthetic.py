"""Random layered combinational circuits with ISCAS-like statistics, used for training.

ISCAS-85 circuits are shallow (depth about 10-125) with few outputs and a lot of
reconvergent fanout. The generator builds circuits level by level: most fanins
come from the previous level, some skip back a few levels, and unused nodes are
preferred so that little logic dangles. Nodes without fanout become outputs.
"""
from __future__ import annotations

import numpy as np

from .bench import Circuit

_TYPES = ["NAND", "AND", "OR", "NOR", "NOT", "XOR", "XNOR", "BUFF"]


def layered_circuit(n_inputs: int, n_gates: int, depth: int, rng: np.random.Generator,
                    p_unused: float = 0.7, xor_frac: float = 0.08,
                    name: str = "synth") -> Circuit:
    probs = np.array([0.32, 0.14, 0.10, 0.10, 0.18, xor_frac, xor_frac / 2, 0.04])
    probs /= probs.sum()
    types = ["INPUT"] * n_inputs
    fanins: list[list[int]] = [[] for _ in range(n_inputs)]
    levels = [list(range(n_inputs))]
    used = np.zeros(n_inputs + n_gates, dtype=bool)
    per_level = np.diff(np.linspace(0, n_gates, depth + 1).astype(int))
    for lvl in range(1, depth + 1):
        current = []
        for _ in range(per_level[lvl - 1]):
            t = str(rng.choice(_TYPES, p=probs))
            if t in ("NOT", "BUFF"):
                k = 1
            elif t in ("XOR", "XNOR"):
                k = 2
            else:
                k = int(rng.choice([2, 3, 4], p=[0.7, 0.22, 0.08]))
            chosen: set[int] = set()
            for _ in range(50):
                if len(chosen) >= k:
                    break
                r = rng.random()
                if r < 0.6 or lvl == 1:
                    back = 1
                elif r < 0.9:
                    back = int(rng.integers(2, min(4, lvl) + 1))
                else:
                    back = int(rng.integers(1, lvl + 1))
                pool = levels[lvl - back]
                unused = [u for u in pool if not used[u]]
                src = unused if (unused and rng.random() < p_unused) else pool
                chosen.add(int(src[rng.integers(len(src))]))
            if t not in ("NOT", "BUFF") and len(chosen) == 1:
                t = "NOT"  # could not find a second distinct fanin
            v = len(types)
            types.append(t)
            fanins.append(sorted(chosen))
            used[list(chosen)] = True
            current.append(v)
        levels.append(current if current else levels[-1])
    n = len(types)
    has_fanout = np.zeros(n, dtype=bool)
    for fis in fanins:
        has_fanout[fis] = True
    outputs = [v for v in range(n_inputs, n) if not has_fanout[v]]
    return Circuit(name=name, names=[f"n{i}" for i in range(n)], types=types,
                   fanins=fanins, outputs=outputs)


def random_suite(count: int, seed: int, gates_range=(80, 900)) -> list[Circuit]:
    """A reproducible set of random circuits with varied size, depth and XOR content."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        g = int(rng.integers(*gates_range))
        depth = int(np.clip(rng.normal(3.0 * np.sqrt(g) / 2, 4), 8, 60))
        n_in = int(np.clip(rng.normal(0.12 * g, 0.04 * g), 6, 250))
        out.append(layered_circuit(
            n_in, g, depth, rng,
            p_unused=float(rng.uniform(0.4, 0.9)),
            xor_frac=float(rng.choice([0.02, 0.08, 0.25])),
            name=f"synth_{seed}_{i:03d}"))
    return out
