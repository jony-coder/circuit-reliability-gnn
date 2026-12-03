"""Fast checks of the GNN, training loop and Integrated Gradients (needs torch)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from crgnn.dataset import label_circuit  # noqa: E402
from crgnn.explain import deletion_test, integrated_gradients  # noqa: E402
from crgnn.synthetic import random_suite  # noqa: E402
from crgnn.train import Config, graph_tensors, predict, train_model  # noqa: E402


@pytest.fixture(scope="module")
def graphs():
    out = []
    for c in random_suite(4, seed=5, gates_range=(60, 120)):
        g = label_circuit(c, words=4, seed=0)
        g["name"] = c.name
        out.append(g)
    return out


@pytest.mark.parametrize("cfg", [
    Config("mlp", num_layers=0, epochs=3),
    Config("gnn_struct", num_layers=2, use_cop=False, residual_on_cop=False, epochs=3),
    Config("gnn_cop", num_layers=2, epochs=3),
])
def test_training_runs(graphs, cfg):
    model, hist = train_model(cfg, graphs[:3], graphs[3:], seed=0, verbose=False)
    p, _ = predict(model, graphs[3], cfg.use_cop)
    assert p.shape == graphs[3]["y"].shape
    assert np.all((p >= 0) & (p <= 1))
    assert len(hist) == 3


def test_integrated_gradients_completeness(graphs):
    cfg = Config("gnn_cop", num_layers=2, epochs=2)
    model, _ = train_model(cfg, graphs[:3], graphs[3:], seed=0, verbose=False)
    x, ei, _, mask = graph_tensors(graphs[3], cfg.use_cop)
    ref = x.mean(dim=0)
    target = int(torch.nonzero(mask)[0])
    attr, gap = integrated_gradients(model, x, ei, target, ref, steps=64)
    assert attr.shape == x.shape
    with torch.no_grad():
        delta = abs((model(x, ei)[target] - model(ref.expand_as(x), ei)[target]).item())
    assert gap <= 0.05 * delta + 1e-3  # IG attributions sum to the prediction change
    res = deletion_test(model, x, ei, target, attr.abs().sum(1).numpy(), ref, hops=2, k=3,
                        n_random=5)
    assert res["field_size"] >= 1 and res["ig_change"] >= 0
    assert "advantage_nbr" in res and res["ig_change_nbr"] >= 0
