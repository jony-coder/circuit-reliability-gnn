"""Helpers for the Streamlit demo (no Streamlit or torch imports, so they are testable)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .bench import Circuit


def circuit_to_bench(c: Circuit) -> str:
    lines = [f"# {c.name}"]
    lines += [f"INPUT({c.names[i]})" for i in c.inputs]
    lines += [f"OUTPUT({c.names[o]})" for o in c.outputs]
    for v in range(c.n):
        if c.types[v] != "INPUT":
            args = ", ".join(c.names[u] for u in c.fanins[v])
            lines.append(f"{c.names[v]} = {c.types[v]}({args})")
    return "\n".join(lines) + "\n"


def layout(c: Circuit) -> tuple[np.ndarray, np.ndarray]:
    """Level-based layout: x = logic level, y = position within the level, centred.

    Within a level, nodes are ordered by the mean y of their fanins, which
    shortens wires and makes the drawing readable.
    """
    lv = c.levels()
    y = np.zeros(c.n)
    for level in range(int(lv.max()) + 1):
        nodes = np.flatnonzero(lv == level)
        if level > 0:
            key = [np.mean([y[u] for u in c.fanins[v]]) if c.fanins[v] else 0.0 for v in nodes]
            nodes = nodes[np.argsort(key, kind="stable")]
        y[nodes] = np.arange(len(nodes)) - (len(nodes) - 1) / 2
    return lv.astype(float), y


def node_table(c: Circuit, **columns: np.ndarray) -> pd.DataFrame:
    x, y = layout(c)
    is_out = np.zeros(c.n, dtype=bool)
    is_out[c.outputs] = True
    df = pd.DataFrame({"node": c.names, "type": c.types, "level": x.astype(int), "x": x, "y": y,
                       "fanout": [len(f) for f in c.fanouts], "is_output": is_out})
    for k, v in columns.items():
        if v is not None:
            df[k] = np.asarray(v, dtype=float)
    return df


def edge_table(c: Circuit, nodes: pd.DataFrame) -> pd.DataFrame:
    ei = c.edge_index()
    return pd.DataFrame({"x": nodes.x.values[ei[0]], "y": nodes.y.values[ei[0]],
                         "x2": nodes.x.values[ei[1]], "y2": nodes.y.values[ei[1]]})


def training_iscas(results_dir: Path) -> list[str]:
    """ISCAS circuits used for training, read from the run's summary.md."""
    summary = results_dir / "summary.md"
    if not summary.exists():
        return []
    m = re.search(r"\+ ISCAS ([^.]+)\.", summary.read_text())
    return [s.strip() for s in m.group(1).split(",")] if m else []


def error_metrics(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict:
    t, p = truth[mask], pred[mask]
    rank = lambda a: np.argsort(np.argsort(a, kind="stable"), kind="stable")  # noqa: E731
    spear = float(np.corrcoef(rank(t), rank(p))[0, 1]) if len(t) > 2 and t.std() > 0 else float("nan")
    return {"MAE": float(np.abs(t - p).mean()), "RMSE": float(np.sqrt(((t - p) ** 2).mean())),
            "max error": float(np.abs(t - p).max()), "Spearman": spear}
