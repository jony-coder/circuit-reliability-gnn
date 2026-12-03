"""Parse ISCAS-style .bench netlists into a topologically ordered Circuit."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GATE_TYPES = ["INPUT", "AND", "NAND", "OR", "NOR", "XOR", "XNOR", "NOT", "BUFF"]
_ALIASES = {"BUF": "BUFF", "INV": "NOT"}
_LINE = re.compile(r"^\s*([^\s=]+)\s*=\s*([A-Za-z]+)\s*\(([^)]*)\)\s*$")
_IO = re.compile(r"^\s*(INPUT|OUTPUT)\s*\(\s*([^)\s]+)\s*\)\s*$", re.IGNORECASE)


@dataclass
class Circuit:
    """Combinational circuit. Node ids 0..n-1 are in topological order."""

    name: str
    names: list[str]
    types: list[str]
    fanins: list[list[int]]
    outputs: list[int]
    _fanouts: list[list[int]] | None = field(default=None, repr=False)

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def inputs(self) -> list[int]:
        return [i for i, t in enumerate(self.types) if t == "INPUT"]

    @property
    def n_gates(self) -> int:
        return sum(t != "INPUT" for t in self.types)

    @property
    def fanouts(self) -> list[list[int]]:
        if self._fanouts is None:
            fo: list[list[int]] = [[] for _ in range(self.n)]
            for g, fis in enumerate(self.fanins):
                for f in fis:
                    fo[f].append(g)
            self._fanouts = fo
        return self._fanouts

    def edge_index(self) -> np.ndarray:
        """(2, E) array of directed edges fanin -> gate."""
        src = [f for g, fis in enumerate(self.fanins) for f in fis]
        dst = [g for g, fis in enumerate(self.fanins) for _ in fis]
        return np.array([src, dst], dtype=np.int64).reshape(2, -1)

    def levels(self) -> np.ndarray:
        """Longest path from any primary input."""
        lv = np.zeros(self.n, dtype=np.int64)
        for g, fis in enumerate(self.fanins):
            if fis:
                lv[g] = 1 + max(lv[f] for f in fis)
        return lv

    def reverse_levels(self) -> tuple[np.ndarray, np.ndarray]:
        """(longest, shortest) path length to any primary output."""
        is_po = np.zeros(self.n, dtype=bool)
        is_po[self.outputs] = True
        inf = 10**9
        lng = np.full(self.n, -1, dtype=np.int64)
        sht = np.full(self.n, inf, dtype=np.int64)
        for v in range(self.n - 1, -1, -1):
            if is_po[v]:
                lng[v] = max(lng[v], 0)
                sht[v] = 0
            for g in self.fanouts[v]:
                if lng[g] >= 0:
                    lng[v] = max(lng[v], lng[g] + 1)
                    sht[v] = min(sht[v], sht[g] + 1)
        lng[lng < 0] = 0
        sht[sht == inf] = 0
        return lng, sht

    def summary(self) -> str:
        return (f"{self.name}: {len(self.inputs)} inputs, {len(self.outputs)} outputs, "
                f"{self.n_gates} gates, depth {int(self.levels().max())}")


def parse_bench(text: str, name: str = "circuit") -> Circuit:
    inputs: list[str] = []
    outputs: list[str] = []
    defs: dict[str, tuple[str, list[str]]] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = _IO.match(line)
        if m:
            (inputs if m.group(1).upper() == "INPUT" else outputs).append(m.group(2))
            continue
        m = _LINE.match(line)
        if not m:
            raise ValueError(f"Cannot parse line: {raw!r}")
        out, gtype, args = m.group(1), m.group(2).upper(), m.group(3)
        gtype = _ALIASES.get(gtype, gtype)
        if gtype not in GATE_TYPES[1:]:
            raise ValueError(f"Unsupported gate type {gtype!r} (only combinational circuits)")
        defs[out] = (gtype, [a.strip() for a in args.split(",") if a.strip()])

    # Kahn topological sort
    all_nodes = list(dict.fromkeys(inputs + list(defs)))
    indeg = {v: 0 for v in all_nodes}
    children: dict[str, list[str]] = {v: [] for v in all_nodes}
    for out, (_, fis) in defs.items():
        for f in fis:
            if f not in indeg:
                raise ValueError(f"Signal {f!r} used by {out!r} is never defined")
            children[f].append(out)
            indeg[out] += 1
    order: list[str] = [v for v in all_nodes if indeg[v] == 0]
    head = 0
    while head < len(order):
        v = order[head]
        head += 1
        for c in children[v]:
            indeg[c] -= 1
            if indeg[c] == 0:
                order.append(c)
    if len(order) != len(all_nodes):
        raise ValueError("Circuit has a combinational loop")

    idx = {v: i for i, v in enumerate(order)}
    types = ["INPUT" if v not in defs else defs[v][0] for v in order]
    fanins = [[] if v not in defs else [idx[f] for f in defs[v][1]] for v in order]
    outs = list(dict.fromkeys(idx[o] for o in outputs))
    return Circuit(name=name, names=order, types=types, fanins=fanins, outputs=outs)


def load_bench(path: str | Path) -> Circuit:
    path = Path(path)
    return parse_bench(path.read_text(), name=path.stem)
