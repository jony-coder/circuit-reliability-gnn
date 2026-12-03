"""Build and cache labelled graphs (features, edges, Monte Carlo EPP labels)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .bench import Circuit, load_bench
from .features import node_features
from .simulate import error_propagation_probability


def label_circuit(c: Circuit, words: int, seed: int) -> dict:
    t0 = time.perf_counter()
    epp = error_propagation_probability(c, words=words, seed=seed)
    mc_seconds = time.perf_counter() - t0
    return {
        "x": node_features(c),
        "edge_index": c.edge_index(),
        "y": epp.astype(np.float32),
        "mc_seconds": np.float32(mc_seconds),
        "n_vectors": np.int64(64 * words),
    }


def save_graph(path: Path, c: Circuit, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data, name=np.array(c.name),
                        bench=np.array(json.dumps({"types": c.types, "fanins": c.fanins,
                                                   "outputs": c.outputs, "names": c.names})))


def load_graph(path: Path) -> dict:
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out["name"] = str(out["name"])
    return out


def circuit_from_graph(g: dict) -> Circuit:
    b = json.loads(str(g["bench"]))
    return Circuit(name=g["name"], names=b["names"], types=b["types"],
                   fanins=b["fanins"], outputs=b["outputs"])


def build_or_load(c: Circuit, cache_dir: Path, words: int, seed: int = 0) -> dict:
    path = cache_dir / f"{c.name}_w{words}.npz"
    if not path.exists():
        save_graph(path, c, label_circuit(c, words, seed))
    return load_graph(path)


def load_bench_dir(bench_dir: Path, names: list[str] | None = None) -> list[Circuit]:
    files = sorted(bench_dir.glob("*.bench"))
    if names is not None:
        files = [f for f in files if f.stem in names]
    return [load_bench(f) for f in files]
