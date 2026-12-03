"""Integrated Gradients for GNN reliability predictions, with faithfulness tests.

For a target node t, IG attributes the predicted EPP of t to every input
feature of every node in the circuit. Summing |attribution| over features gives
a node ranking ("which gates drive this prediction"); summing over nodes gives
a feature ranking.

Faithfulness (deletion test): replace the features of the top-k ranked nodes
with the reference vector and measure the change in the prediction for t.
Compare with k nodes drawn at random from t's receptive field, i.e. the nodes
the GNN can actually see. A positive gap means the ranking points at nodes the
model relies on.
"""
from __future__ import annotations

import numpy as np
import torch


def integrated_gradients(model, x: torch.Tensor, edge_index: torch.Tensor, target: int,
                         reference: torch.Tensor, steps: int = 32) -> tuple[torch.Tensor, float]:
    """Returns (attributions with the shape of x, completeness gap)."""
    model.eval()
    ref = reference.expand_as(x)
    total = torch.zeros_like(x)
    for k in range(1, steps + 1):  # right Riemann sum
        xi = (ref + (k / steps) * (x - ref)).detach().requires_grad_(True)
        out = model(xi, edge_index)[target]
        (grad,) = torch.autograd.grad(out, xi)
        total += grad
    attr = (x - ref) * total / steps
    with torch.no_grad():
        delta = (model(x, edge_index)[target] - model(ref, edge_index)[target]).item()
    gap = abs(attr.sum().item() - delta)
    return attr.detach(), gap


def receptive_field(edge_index: np.ndarray, n: int, target: int, hops: int) -> np.ndarray:
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for s, d in edge_index.T:
        nbrs[s].append(d)
        nbrs[d].append(s)
    seen = {target}
    frontier = [target]
    for _ in range(hops):
        nxt = []
        for v in frontier:
            for u in nbrs[v]:
                if u not in seen:
                    seen.add(u)
                    nxt.append(u)
        frontier = nxt
    return np.array(sorted(seen))


@torch.no_grad()
def _pred_with_replaced(model, x, edge_index, nodes, reference, target) -> float:
    xr = x.clone()
    xr[torch.as_tensor(np.asarray(nodes), dtype=torch.long)] = reference
    return model(xr, edge_index)[target].item()


def deletion_test(model, x, edge_index, target, node_scores: np.ndarray, reference,
                  hops: int, k: int = 5, n_random: int = 30, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        base = model(x, edge_index)[target].item()
    field = receptive_field(edge_index.cpu().numpy(), x.size(0), target, hops)
    k = min(k, len(field))
    top = np.argsort(-node_scores)[:k]
    top_drop = abs(base - _pred_with_replaced(model, x, edge_index, top, reference, target))
    rand_drops = []
    for _ in range(n_random):
        r = rng.choice(field, size=k, replace=False)
        rand_drops.append(abs(base - _pred_with_replaced(model, x, edge_index, r, reference, target)))
    return {"pred": base, "k": k, "field_size": len(field), "ig_change": top_drop,
            "random_change": float(np.mean(rand_drops)),
            "advantage": top_drop - float(np.mean(rand_drops)),
            "top_in_field": float(np.isin(top, field).mean())}
