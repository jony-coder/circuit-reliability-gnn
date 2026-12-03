"""Explain GNN reliability predictions with Integrated Gradients and test faithfulness.

    python explain_predictions.py --circuit c880 --targets 50

Needs results/gnn_cop.pt from run_experiments.py. For each sampled gate, IG
attributes its predicted error-propagation probability to the features of all
nodes. Outputs:
  results/explain_<circuit>_targets.csv   per-gate deletion test + completeness gap
  results/explain_<circuit>_features.csv  which features the model relies on
  results/explain_<circuit>.png           feature importance + deletion test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from crgnn.bench import load_bench
from crgnn.dataset import build_or_load
from crgnn.explain import deletion_test, integrated_gradients
from crgnn.features import ALL_FEATURES, feature_columns
from crgnn.train import graph_tensors, load_checkpoint

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", default="c880")
    ap.add_argument("--targets", type=int, default=50)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--words", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results", help="folder with gnn_cop.pt")
    args = ap.parse_args()

    model, cfg, feature_mean = load_checkpoint(ROOT / args.results / "gnn_cop.pt")
    c = load_bench(ROOT / "data" / "bench" / f"{args.circuit}.bench")
    g = build_or_load(c, ROOT / "data" / "processed", args.words)
    x, ei, y, mask = graph_tensors(g, cfg.use_cop)
    cols = feature_columns(cfg.use_cop)
    names = [ALL_FEATURES[i] for i in cols]
    reference = torch.tensor(feature_mean[cols], dtype=torch.float32)

    rng = np.random.default_rng(args.seed)
    candidates = np.flatnonzero(mask.numpy())
    targets = rng.choice(candidates, size=min(args.targets, len(candidates)), replace=False)

    rows, feat_imp = [], np.zeros(len(cols))
    for i, t in enumerate(targets):
        t = int(t)
        attr, gap = integrated_gradients(model, x, ei, t, reference, args.steps)
        a = attr.abs().numpy()
        feat_imp += a.sum(axis=0) / max(a.sum(), 1e-12)
        res = deletion_test(model, x, ei, t, a.sum(axis=1), reference,
                            hops=max(cfg.num_layers, 1), k=args.k, seed=args.seed + i)
        rows.append({"node": c.names[t], "type": c.types[t], "true_epp": float(y[t]),
                     "completeness_gap": gap, **res})
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(targets)} gates explained", flush=True)

    df = pd.DataFrame(rows)
    out = ROOT / args.results
    df.to_csv(out / f"explain_{args.circuit}_targets.csv", index=False)
    fi = pd.Series(feat_imp / len(targets), index=names).sort_values(ascending=False)
    fi.rename("mean_share_of_abs_attribution").to_csv(out / f"explain_{args.circuit}_features.csv")

    print(f"\n{args.circuit}: {len(df)} gates, k = {args.k} nodes removed")
    print(f"  explained gate itself in IG top-k: {df.target_in_ig_topk.mean():.0%} of gates")
    for tag, label in [("all", "all nodes (target may be in top-k)"),
                       ("nbr", "neighbours only (target excluded)")]:
        if f"advantage_{tag}" not in df:
            continue
        print(f"  [{label}]")
        print(f"    prediction change, IG top-k: {df[f'ig_change_{tag}'].mean():.4f}   "
              f"random k: {df[f'random_change_{tag}'].mean():.4f}   "
              f"(median {df[f'ig_change_{tag}'].median():.4f} vs {df[f'random_change_{tag}'].median():.4f})")
        print(f"    mean IG advantage: {df[f'advantage_{tag}'].mean():.4f}  "
              f"(IG better on {(df[f'advantage_{tag}'] > 0).mean():.0%} of gates)")
    print(f"  median completeness gap: {df.completeness_gap.median():.4f}")
    print("  top features:", ", ".join(f"{k} {v:.2f}" for k, v in fi.head(5).items()))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fi.iloc[::-1].plot.barh(ax=axes[0])
    axes[0].set_title("Share of |IG attribution| per feature")
    axes[1].boxplot([df.ig_change_all, df.random_change_all, df.ig_change_nbr, df.random_change_nbr])
    axes[1].set_xticks([1, 2, 3, 4], ["IG top-k\n(all)", "random\n(all)",
                                      "IG top-k\n(neighbours)", "random\n(neighbours)"])
    axes[1].set_ylabel("|change in predicted EPP|")
    axes[1].set_title(f"Deletion test on {args.circuit} (k = {args.k})")
    fig.tight_layout()
    fig.savefig(out / f"explain_{args.circuit}.png", dpi=150)


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
