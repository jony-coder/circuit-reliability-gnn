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
    """Deletion test, run twice.

    * all nodes: the IG top-k may include the explained gate itself. With a
      COP residual, the gate's own features dominate its prediction, so this
      variant is an easy test.
    * neighbours only: the explained gate is excluded from both the IG ranking
      and the random draws. This asks whether IG finds which *other* gates matter.
    """
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        base = model(x, edge_index)[target].item()
    field = receptive_field(edge_index.cpu().numpy(), x.size(0), target, hops)
    out = {"pred": base, "field_size": len(field)}
    order = np.argsort(-node_scores)
    out["target_in_ig_topk"] = bool(target in order[:min(k, len(field))])
    for tag, pool, ranking in [("all", field, order),
                               ("nbr", field[field != target], order[order != target])]:
        kk = min(k, len(pool))
        if kk == 0:
            continue
        top = ranking[:kk]
        top_drop = abs(base - _pred_with_replaced(model, x, edge_index, top, reference, target))
        rand = [abs(base - _pred_with_replaced(model, x, edge_index,
                                               rng.choice(pool, size=kk, replace=False),
                                               reference, target)) for _ in range(n_random)]
        out[f"ig_change_{tag}"] = top_drop
        out[f"random_change_{tag}"] = float(np.mean(rand))
        out[f"advantage_{tag}"] = top_drop - float(np.mean(rand))
        out[f"top_in_field_{tag}"] = float(np.isin(top, field).mean())
    # backwards-compatible keys (all-nodes variant)
    out.update(k=min(k, len(field)), ig_change=out["ig_change_all"],
               random_change=out["random_change_all"], advantage=out["advantage_all"])
    return out
