"""Checks for the demo helpers."""
from pathlib import Path

import numpy as np

from crgnn.bench import load_bench, parse_bench
from crgnn.demo import circuit_to_bench, edge_table, error_metrics, layout, node_table, training_iscas
from crgnn.structured import structured_circuit

ROOT = Path(__file__).resolve().parents[1]


def test_bench_round_trip():
    c = structured_circuit(np.random.default_rng(0), 120)
    c2 = parse_bench(circuit_to_bench(c), "rt")
    assert (c2.n, c2.n_gates, len(c2.outputs)) == (c.n, c.n_gates, len(c.outputs))
    assert sorted(c2.types) == sorted(c.types)


def test_layout_and_tables():
    c = load_bench(ROOT / "data/bench/c17.bench")
    x, y = layout(c)
    assert len(x) == c.n and x.max() == 3
    nodes = node_table(c, gnn=np.zeros(c.n), mc=None)
    assert "gnn" in nodes and "mc" not in nodes
    assert len(edge_table(c, nodes)) == c.edge_index().shape[1]


def test_training_list_parsed(tmp_path):
    (tmp_path / "summary.md").write_text(
        "# Results\n\nTraining data: mixed (240 circuits) + ISCAS c17, c432, c499. Monte Carlo ...")
    assert training_iscas(tmp_path) == ["c17", "c432", "c499"]
    assert training_iscas(tmp_path / "missing") == []


def test_error_metrics():
    t = np.array([0.1, 0.5, 0.9, 1.0])
    m = error_metrics(t, t + 0.1, np.array([True, True, True, False]))
    assert abs(m["MAE"] - 0.1) < 1e-12 and abs(m["Spearman"] - 1) < 1e-12
