"""COP testability measures (Brglez, 1984) as the analytical baseline.

COP assumes all signals are independent. C1 is the probability a signal is 1;
observability is the probability a change on the signal reaches an output.
COP observability is a classic closed-form estimate of error-propagation
probability; it is exact on fanout-free circuits and drifts where
reconvergent fanout creates correlated signals.
"""
from __future__ import annotations

import numpy as np

from .bench import Circuit


def signal_probability(c: Circuit) -> np.ndarray:
    p = np.zeros(c.n)
    for v in range(c.n):
        t, fi = c.types[v], c.fanins[v]
        q = p[fi]
        if t == "INPUT":
            p[v] = 0.5
        elif t in ("AND", "NAND"):
            a = float(np.prod(q))
            p[v] = a if t == "AND" else 1 - a
        elif t in ("OR", "NOR"):
            o = 1 - float(np.prod(1 - q))
            p[v] = o if t == "OR" else 1 - o
        elif t in ("XOR", "XNOR"):
            x = 0.0
            for qi in q:
                x = x * (1 - qi) + qi * (1 - x)
            p[v] = x if t == "XOR" else 1 - x
        elif t == "NOT":
            p[v] = 1 - q[0]
        else:  # BUFF
            p[v] = q[0]
    return p


def observability(c: Circuit, p: np.ndarray | None = None) -> np.ndarray:
    if p is None:
        p = signal_probability(c)
    is_po = np.zeros(c.n, dtype=bool)
    is_po[c.outputs] = True
    obs = np.zeros(c.n)
    for v in range(c.n - 1, -1, -1):
        if is_po[v]:
            obs[v] = 1.0
            continue
        miss = 1.0  # probability that no fanout branch propagates the error
        for g in c.fanouts[v]:
            t = c.types[g]
            others = [u for u in c.fanins[g] if u != v]
            if t in ("AND", "NAND"):
                sens = float(np.prod(p[others])) if others else 1.0
            elif t in ("OR", "NOR"):
                sens = float(np.prod(1 - p[others])) if others else 1.0
            else:  # XOR, XNOR, NOT, BUFF always pass a change through
                sens = 1.0
            miss *= 1 - obs[g] * sens
        obs[v] = 1 - miss
    return obs
