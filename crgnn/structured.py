"""Random circuits composed of real datapath blocks.

ISCAS-85 circuits are built from adders, multipliers, comparators, ECC logic,
multiplexers and ALUs. Those blocks are full of reconvergent fanout, which is
exactly where independence-based estimates such as COP fail. Random DAGs miss
this structure, so a model trained only on them does not transfer to real
netlists. This generator composes random instances of such blocks, chaining
some blocks on the outputs of earlier ones, and builds each block either from
AND/OR/XOR gates or NAND gates only (c1355 is c499 rewritten with NANDs).
"""
from __future__ import annotations

import numpy as np

from .bench import Circuit


class Builder:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.types: list[str] = []
        self.fanins: list[list[int]] = []
        self.nand_style = False

    # primitives ---------------------------------------------------------
    def inp(self) -> int:
        self.types.append("INPUT")
        self.fanins.append([])
        return len(self.types) - 1

    def gate(self, t: str, *ins: int) -> int:
        ins_l = list(dict.fromkeys(ins))  # no duplicated fanins
        if len(ins_l) == 1 and t not in ("NOT", "BUFF"):
            t = {"AND": "BUFF", "OR": "BUFF", "NAND": "NOT", "NOR": "NOT",
                 "XOR": None, "XNOR": None}[t] or "BUFF"
        self.types.append(t)
        self.fanins.append(ins_l)
        return len(self.types) - 1

    def wide(self, t: str, ins: list[int]) -> int:
        """Multi-input AND/OR/NAND/NOR as a tree of gates with fanin <= 4."""
        base = {"AND": "AND", "NAND": "AND", "OR": "OR", "NOR": "OR"}[t]
        level = list(ins)
        while len(level) > 4:
            level = [self.gate(base, *level[i:i + 4]) if len(level[i:i + 4]) > 1 else level[i]
                     for i in range(0, len(level), 4)]
        return self.gate(t, *level)

    def not_(self, a):
        return self.gate("NOT", a)

    def and_(self, a, b):
        return self.gate("NOT", self.gate("NAND", a, b)) if self.nand_style else self.gate("AND", a, b)

    def or_(self, a, b):
        if self.nand_style:
            return self.gate("NAND", self.gate("NOT", a), self.gate("NOT", b))
        return self.gate("OR", a, b)

    def xor(self, a, b):
        if self.nand_style:
            n1 = self.gate("NAND", a, b)
            return self.gate("NAND", self.gate("NAND", a, n1), self.gate("NAND", b, n1))
        return self.gate("XOR", a, b)

    def mux2(self, a, b, s):
        """s ? b : a"""
        if self.nand_style:
            return self.gate("NAND", self.gate("NAND", a, self.not_(s)), self.gate("NAND", b, s))
        return self.gate("OR", self.gate("AND", a, self.not_(s)), self.gate("AND", b, s))

    # datapath blocks -----------------------------------------------------
    def full_adder(self, a, b, c):
        p = self.xor(a, b)
        s = self.xor(p, c)
        if self.nand_style:
            cout = self.gate("NAND", self.gate("NAND", a, b), self.gate("NAND", p, c))
        else:
            cout = self.or_(self.and_(a, b), self.and_(p, c))
        return s, cout

    def adder(self, A, B, cin=None):
        S, c = [], cin
        for a, b in zip(A, B):
            if c is None:
                S.append(self.xor(a, b))
                c = self.and_(a, b)
            else:
                s, c = self.full_adder(a, b, c)
                S.append(s)
        return S + [c]

    def add_rows(self, row, acc):
        """row + acc where len(acc) <= len(row); returns len(row)+1 bits."""
        S, c = [], None
        for i, a in enumerate(row):
            if i < len(acc):
                if c is None:
                    S.append(self.xor(a, acc[i]))
                    c = self.and_(a, acc[i])
                else:
                    s, c = self.full_adder(a, acc[i], c)
                    S.append(s)
            elif c is None:
                S.append(a)
            else:
                S.append(self.xor(a, c))
                c = self.and_(a, c)
        return S + ([c] if c is not None else [])

    def multiplier(self, A, B):
        """Array multiplier, LSB first; returns the product bits."""
        acc = [self.and_(a, B[0]) for a in A]
        out = [acc[0]]
        acc = acc[1:]
        for b in B[1:]:
            acc = self.add_rows([self.and_(a, b) for a in A], acc)
            out.append(acc[0])
            acc = acc[1:]
        return out + acc

    def comparator(self, A, B):
        eqs = [self.not_(self.xor(a, b)) for a, b in zip(A, B)]
        eq = self.wide("AND", eqs)
        gt = self.and_(A[0], self.not_(B[0]))  # LSB first; build MSB-priority chain
        for a, b, e in zip(A[1:], B[1:], eqs[1:]):
            gt = self.or_(self.and_(a, self.not_(b)), self.and_(e, gt))
        return [eq, gt]

    def ecc(self, D, C):
        """Single-error-correcting decoder in the style of c499."""
        k = len(C)
        codes = []
        while len(codes) < len(D):
            code = int(self.rng.integers(1, 2**k))
            if bin(code).count("1") >= 2 and code not in codes:
                codes.append(code)
        syn = []
        for j in range(k):
            members = [d for d, code in zip(D, codes) if code >> j & 1] + [C[j]]
            s = members[0]
            for m in members[1:]:
                s = self.xor(s, m)
            syn.append(s)
        nsyn = [self.not_(s) for s in syn]
        out = []
        for d, code in zip(D, codes):
            match = self.wide("AND", [syn[j] if code >> j & 1 else nsyn[j] for j in range(k)])
            out.append(self.xor(d, match))
        return out

    def mux_tree(self, D, S):
        level = list(D)
        for s in S:
            level = [self.mux2(level[i], level[i + 1], s) if i + 1 < len(level) else level[i]
                     for i in range(0, len(level), 2)]
        return level

    def alu(self, A, B, op):
        sums = self.adder(A, B)[:len(A)]
        out = []
        for a, b, s in zip(A, B, sums):
            out.append(self.mux_tree([self.and_(a, b), self.or_(a, b), self.xor(a, b), s], op)[0])
        return out

    def decoder(self, S):
        n = [self.not_(s) for s in S]
        return [self.wide("AND", [S[j] if i >> j & 1 else n[j] for j in range(len(S))])
                for i in range(2 ** len(S))]


def structured_circuit(rng: np.random.Generator, target_gates: int, name: str = "struct",
                       reuse_prob: float = 0.5, nand_prob: float = 0.35) -> Circuit:
    b = Builder(rng)
    pool: list[int] = []  # outputs of earlier blocks, available for chaining

    def operands(k: int) -> list[int]:
        if pool and rng.random() < reuse_prob:
            take = list(rng.choice(pool, size=min(k, len(pool)), replace=False))
            return [int(t) for t in take] + [b.inp() for _ in range(k - len(take))]
        return [b.inp() for _ in range(k)]

    while sum(t != "INPUT" for t in b.types) < target_gates:
        b.nand_style = rng.random() < nand_prob
        kind = rng.choice(["adder", "mult", "cmp", "ecc", "mux", "alu", "dec"],
                          p=[0.2, 0.15, 0.15, 0.15, 0.12, 0.15, 0.08])
        if kind == "adder":
            n = int(rng.integers(4, 17))
            outs = b.adder(operands(n), operands(n), operands(1)[0] if rng.random() < 0.5 else None)
        elif kind == "mult":
            n, m = int(rng.integers(3, 9)), int(rng.integers(3, 9))
            outs = b.multiplier(operands(n), operands(m))
        elif kind == "cmp":
            n = int(rng.integers(4, 17))
            outs = b.comparator(operands(n), operands(n))
        elif kind == "ecc":
            k = int(rng.integers(4, 7))
            outs = b.ecc(operands(int(rng.integers(k + 2, min(2**k - k - 1, 24) + 1))), operands(k))
        elif kind == "mux":
            s = int(rng.integers(2, 5))
            outs = b.mux_tree(operands(2 ** s), operands(s))
        elif kind == "alu":
            n = int(rng.integers(4, 9))
            outs = b.alu(operands(n), operands(n), operands(2))
        else:
            outs = b.decoder(operands(int(rng.integers(2, 5))))
        pool.extend(outs)

    n = len(b.types)
    has_fanout = np.zeros(n, dtype=bool)
    for fis in b.fanins:
        has_fanout[fis] = True
    outputs = [v for v in range(n) if not has_fanout[v] and b.types[v] != "INPUT"]
    return Circuit(name=name, names=[f"n{i}" for i in range(n)], types=b.types,
                   fanins=b.fanins, outputs=outputs)


def structured_suite(count: int, seed: int, gates_range=(80, 900)) -> list[Circuit]:
    rng = np.random.default_rng(seed)
    return [structured_circuit(rng, int(rng.integers(*gates_range)),
                               name=f"struct_{seed}_{i:03d}",
                               reuse_prob=float(rng.uniform(0.2, 0.8)),
                               nand_prob=float(rng.choice([0.0, 0.35, 1.0])))
            for i in range(count)]
