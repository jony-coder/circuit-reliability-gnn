"""Node features for the learning models."""
from __future__ import annotations

import numpy as np

from .analytical import observability, signal_probability
from .bench import GATE_TYPES, Circuit

STRUCT_FEATURES = [f"type_{t}" for t in GATE_TYPES] + [
    "log_fanin", "log_fanout", "level", "rev_level_long", "rev_level_short", "is_output",
]
COP_FEATURES = ["cop_c1", "cop_observability"]
ALL_FEATURES = STRUCT_FEATURES + COP_FEATURES


def node_features(c: Circuit) -> np.ndarray:
    """(n, len(ALL_FEATURES)) float32. Depth features are scaled by circuit depth."""
    n = c.n
    onehot = np.zeros((n, len(GATE_TYPES)), dtype=np.float32)
    onehot[np.arange(n), [GATE_TYPES.index(t) for t in c.types]] = 1
    fin = np.array([len(f) for f in c.fanins], dtype=np.float32)
    fout = np.array([len(f) for f in c.fanouts], dtype=np.float32)
    lv = c.levels().astype(np.float32)
    rl, rs = c.reverse_levels()
    depth = max(float(lv.max()), 1.0)
    is_po = np.zeros(n, dtype=np.float32)
    is_po[c.outputs] = 1
    p = signal_probability(c)
    obs = observability(c, p)
    cols = [onehot, np.log1p(fin)[:, None], np.log1p(fout)[:, None], (lv / depth)[:, None],
            (rl / depth)[:, None], (rs / depth)[:, None], is_po[:, None],
            p[:, None].astype(np.float32), obs[:, None].astype(np.float32)]
    return np.concatenate(cols, axis=1).astype(np.float32)


def feature_columns(use_cop: bool) -> list[int]:
    names = ALL_FEATURES if use_cop else STRUCT_FEATURES
    return [ALL_FEATURES.index(f) for f in names]
