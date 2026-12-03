"""Bit-parallel logic simulation and Monte Carlo fault injection.

Each signal holds W uint64 words, so one call simulates 64*W random input vectors.

Two reliability quantities are estimated:

* node error-propagation probability (EPP): the probability that a single
  transient flip at a node changes at least one primary output, under uniformly
  random inputs. This is the per-node label the models learn.
* circuit reliability R(eps): the probability that every primary output is
  correct when every gate output flips independently with probability eps.
"""
from __future__ import annotations

import numpy as np

from .bench import Circuit

_ONES = np.uint64(0xFFFFFFFFFFFFFFFF)

if hasattr(np, "bitwise_count"):
    def popcount(a: np.ndarray) -> int:
        return int(np.bitwise_count(a).sum())
else:  # numpy < 2.0
    def popcount(a: np.ndarray) -> int:
        return int(np.unpackbits(np.ascontiguousarray(a).view(np.uint8)).sum())


def eval_gate(gtype: str, ins: np.ndarray) -> np.ndarray:
    """ins: (k, W) uint64 fanin values -> (W,) uint64."""
    if gtype == "AND":
        return np.bitwise_and.reduce(ins, axis=0)
    if gtype == "NAND":
        return ~np.bitwise_and.reduce(ins, axis=0)
    if gtype == "OR":
        return np.bitwise_or.reduce(ins, axis=0)
    if gtype == "NOR":
        return ~np.bitwise_or.reduce(ins, axis=0)
    if gtype == "XOR":
        return np.bitwise_xor.reduce(ins, axis=0)
    if gtype == "XNOR":
        return ~np.bitwise_xor.reduce(ins, axis=0)
    if gtype == "NOT":
        return ~ins[0]
    if gtype == "BUFF":
        return ins[0].copy()
    raise ValueError(gtype)


def random_inputs(c: Circuit, words: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2**64, size=(len(c.inputs), words), dtype=np.uint64)


def simulate(c: Circuit, pi_words: np.ndarray) -> np.ndarray:
    """Fault-free simulation. Returns (n, W) uint64 node values."""
    W = pi_words.shape[1]
    vals = np.empty((c.n, W), dtype=np.uint64)
    pi_pos = {v: i for i, v in enumerate(c.inputs)}
    for v in range(c.n):
        t = c.types[v]
        vals[v] = pi_words[pi_pos[v]] if t == "INPUT" else eval_gate(t, vals[c.fanins[v]])
    return vals


def _fanout_cone(c: Circuit, v: int, mark: np.ndarray) -> list[int]:
    """Transitive fanout of v (excluding v), in topological order."""
    stack = list(c.fanouts[v])
    cone = []
    while stack:
        u = stack.pop()
        if not mark[u]:
            mark[u] = True
            cone.append(u)
            stack.extend(c.fanouts[u])
    mark[cone] = False
    cone.sort()  # node ids are topological
    return cone


def error_propagation_probability(c: Circuit, words: int = 64, seed: int = 0,
                                  pi_words: np.ndarray | None = None) -> np.ndarray:
    """Monte Carlo EPP for every node (64*words random input vectors).

    Pass pi_words to use explicit input vectors instead (e.g. exhaustive ones).
    """
    if pi_words is None:
        pi_words = random_inputs(c, words, np.random.default_rng(seed))
    words = pi_words.shape[1]
    vals = simulate(c, pi_words)
    fv = vals.copy()
    is_po = np.zeros(c.n, dtype=bool)
    is_po[c.outputs] = True
    mark = np.zeros(c.n, dtype=bool)
    epp = np.zeros(c.n)
    total = 64 * words
    for v in range(c.n):
        if is_po[v]:
            epp[v] = 1.0  # a flip on an output is always visible
            continue
        cone = _fanout_cone(c, v, mark)
        fv[v] = ~vals[v]
        diff = np.zeros(words, dtype=np.uint64)
        for u in cone:
            fv[u] = eval_gate(c.types[u], fv[c.fanins[u]])
            if is_po[u]:
                diff |= fv[u] ^ vals[u]
        epp[v] = popcount(diff) / total
        fv[v] = vals[v]
        if cone:
            fv[cone] = vals[cone]
    return epp


def _bernoulli_words(p: float, words: int, rng: np.random.Generator) -> np.ndarray:
    bits = rng.random(64 * words) < p
    return np.packbits(bits, bitorder="little").view(np.uint64)


def circuit_reliability_mc(c: Circuit, eps: float, words: int = 64, seed: int = 0) -> float:
    """P(all outputs correct) when every gate output flips independently w.p. eps."""
    rng = np.random.default_rng(seed)
    pi = random_inputs(c, words, rng)
    golden = simulate(c, pi)
    pi_pos = {v: i for i, v in enumerate(c.inputs)}
    faulty = np.empty_like(golden)
    for v in range(c.n):
        t = c.types[v]
        if t == "INPUT":
            faulty[v] = pi[pi_pos[v]]
        else:
            faulty[v] = eval_gate(t, faulty[c.fanins[v]]) ^ _bernoulli_words(eps, words, rng)
    err = np.zeros(words, dtype=np.uint64)
    for o in c.outputs:
        err |= faulty[o] ^ golden[o]
    return 1.0 - popcount(err) / (64 * words)


def reliability_from_epp(c: Circuit, epp: np.ndarray, eps: float) -> float:
    """Single-fault approximation: R ~= prod over gates of (1 - eps * EPP_g)."""
    gates = np.array([t != "INPUT" for t in c.types])
    return float(np.prod(1.0 - eps * np.clip(epp[gates], 0.0, 1.0)))
