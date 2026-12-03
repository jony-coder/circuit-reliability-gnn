"""Train on random circuits, test on ISCAS-85: GNN vs MLP vs COP vs Monte Carlo.

    python scripts/download_iscas85.py
    python run_experiments.py            # full run (about 20-40 min on a laptop CPU)
    python run_experiments.py --quick    # smoke test (a few minutes)

Outputs go to results/: per-circuit metrics, a summary table, figures and a
checkpoint of the main model for explain_predictions.py.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from crgnn.dataset import build_or_load, circuit_from_graph, load_bench_dir
from crgnn.features import ALL_FEATURES
from crgnn.simulate import circuit_reliability_mc, reliability_from_epp
from crgnn.structured import structured_suite
from crgnn.synthetic import random_suite
from crgnn.train import Config, predict, regression_metrics, save_checkpoint, train_model

ROOT = Path(__file__).resolve().parent
COP_COL = ALL_FEATURES.index("cop_observability")
OUT_COL = ALL_FEATURES.index("is_output")


def configs(epochs: int) -> list[Config]:
    return [
        Config("mlp_cop", num_layers=0, use_cop=True, residual_on_cop=True, epochs=epochs),
        Config("gnn_struct", num_layers=8, use_cop=False, residual_on_cop=False, epochs=epochs),
        Config("gnn_cop", num_layers=8, use_cop=True, residual_on_cop=True, epochs=epochs),
    ]


def make_suite(kind: str, count: int, seed: int) -> list:
    if kind == "random":
        return random_suite(count, seed)
    if kind == "structured":
        return structured_suite(count, seed)
    n_rand = int(round(0.3 * count))
    return random_suite(n_rand, seed) + structured_suite(count - n_rand, seed + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--words", type=int, default=64, help="64*words Monte Carlo vectors per label")
    ap.add_argument("--n-train", type=int, default=240)
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-4, 1e-3])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--train-data", choices=["mixed", "random", "structured"], default="mixed",
                    help="random layered DAGs, datapath-block circuits, or 30/70 mix")
    ap.add_argument("--iscas-train", nargs="*", default=[],
                    help="ISCAS circuits to add to training, e.g. c432 c499 c880 c1355 c1908")
    args = ap.parse_args()
    if args.quick:
        args.n_train, args.n_val, args.seeds, args.epochs = 40, 10, [0], 20

    cache = ROOT / "data" / "processed"
    res = ROOT / args.out
    res.mkdir(exist_ok=True)

    print("Labelling random training circuits with Monte Carlo fault injection ...", flush=True)
    t0 = time.time()
    train = [build_or_load(c, cache, args.words) for c in make_suite(args.train_data, args.n_train, 100)]
    val = [build_or_load(c, cache, args.words) for c in make_suite(args.train_data, args.n_val, 200)]
    print(f"  {len(train)} train / {len(val)} val circuits ({args.train_data}) "
          f"in {time.time() - t0:.0f}s")

    bench = load_bench_dir(ROOT / "data" / "bench")
    if len(bench) <= 1:
        print("Only c17 found. Run scripts/download_iscas85.py to test on the full ISCAS-85 set.")
    print("Labelling ISCAS-85 test circuits ...", flush=True)
    test = []
    for c in sorted(bench, key=lambda c: c.n):
        t1 = time.time()
        g = build_or_load(c, cache, args.words)
        if c.name in args.iscas_train:
            train.append(g)
            print(f"  {c.summary()}  -> TRAIN", flush=True)
        else:
            test.append(g)
            print(f"  {c.summary()}  ({time.time() - t1:.1f}s)", flush=True)
    # larger generated circuits: size generalisation beyond the training range
    n_big = 2 if args.quick else 4
    test += [build_or_load(c, cache, args.words)
             for c in random_suite(n_big, seed=300, gates_range=(1500, 3500))
             + structured_suite(n_big, seed=301, gates_range=(1500, 3500))]

    feature_mean = np.concatenate([g["x"] for g in train]).mean(axis=0)
    rows = []
    preds: dict[tuple[str, str], list[np.ndarray]] = {}
    for cfg in configs(args.epochs):
        for seed in args.seeds:
            print(f"Training {cfg.name} (seed {seed}) ...", flush=True)
            model, hist = train_model(cfg, train, val, seed, args.device)
            pd.DataFrame(hist).to_csv(res / f"history_{cfg.name}_s{seed}.csv", index=False)
            if cfg.name == "gnn_cop" and seed == args.seeds[0]:
                save_checkpoint(res / "gnn_cop.pt", model, cfg, feature_mean)
            for g in test:
                p, secs = predict(model, g, cfg.use_cop, args.device)
                preds.setdefault((cfg.name, g["name"]), []).append(p)
                m = g["x"][:, OUT_COL] < 0.5
                rows.append({"model": cfg.name, "seed": seed, "circuit": g["name"],
                             "infer_seconds": secs, **regression_metrics(g["y"][m], p[m])})

    for g in test:  # analytical baseline
        m = g["x"][:, OUT_COL] < 0.5
        cop = g["x"][:, COP_COL]
        preds[("cop", g["name"])] = [cop]
        rows.append({"model": "cop", "seed": -1, "circuit": g["name"], "infer_seconds": np.nan,
                     **regression_metrics(g["y"][m], cop[m])})
    df = pd.DataFrame(rows)
    df.to_csv(res / "metrics_per_seed.csv", index=False)

    # circuit-level reliability: multi-fault Monte Carlo vs single-fault estimates
    rel_rows = []
    for g in test:
        c = circuit_from_graph(g)
        for eps in args.eps:
            r_mc = circuit_reliability_mc(c, eps, words=args.words * 4, seed=7)
            row = {"circuit": g["name"], "gates": c.n_gates, "eps": eps, "R_monte_carlo": r_mc,
                   "R_from_mc_epp": reliability_from_epp(c, g["y"], eps)}
            for name in ["cop", "mlp_cop", "gnn_struct", "gnn_cop"]:
                if (name, g["name"]) in preds:
                    p = np.mean(preds[(name, g["name"])], axis=0)
                    row[f"R_{name}"] = reliability_from_epp(c, p, eps)
            rel_rows.append(row)
    rel = pd.DataFrame(rel_rows)
    rel.to_csv(res / "circuit_reliability.csv", index=False)

    timing = pd.DataFrame([{"circuit": g["name"], "nodes": len(g["y"]),
                            "monte_carlo_seconds": float(g["mc_seconds"]),
                            "mc_vectors": int(g["n_vectors"])} for g in test])
    gnn_t = df[df.model == "gnn_cop"].groupby("circuit").infer_seconds.median().rename("gnn_seconds")
    timing = timing.merge(gnn_t, on="circuit")
    timing["speedup"] = timing.monte_carlo_seconds / timing.gnn_seconds
    timing.to_csv(res / "timing.csv", index=False)

    write_summary(df, rel, timing, res, args)
    make_figures(test, preds, df, res)
    print(f"\nDone. See {res / 'summary.md'}")


def write_summary(df, rel, timing, res, args):
    iscas = df[df.circuit.str.startswith("c")]
    synth = df[df.circuit.str.startswith(("synth", "struct"))]
    order = ["cop", "mlp_cop", "gnn_struct", "gnn_cop"]
    lines = ["# Results", "",
             f"Training data: {args.train_data} ({args.n_train} circuits)"
             + (f" + ISCAS {', '.join(args.iscas_train)}" if args.iscas_train else "") + ". "
             f"Monte Carlo labels: {64 * args.words} random vectors per node. "
             f"Seeds: {args.seeds}. Metrics exclude primary outputs (EPP = 1 by definition).", ""]

    def table(sub, title):
        if sub.empty:
            return
        per_seed = sub.groupby(["model", "seed"])[["mae", "rmse", "spearman"]].mean().reset_index()
        agg = per_seed.groupby("model").agg(mae=("mae", "mean"), mae_sd=("mae", "std"),
                                            rmse=("rmse", "mean"), spearman=("spearman", "mean"))
        agg = agg.reindex([m for m in order if m in agg.index])
        lines.extend([f"## {title}", "", "| model | MAE (mean ± sd over seeds) | RMSE | Spearman |",
                      "|---|---|---|---|"])
        for m, r in agg.iterrows():
            sd = "" if np.isnan(r.mae_sd) else f" ± {r.mae_sd:.4f}"
            lines.append(f"| {m} | {r.mae:.4f}{sd} | {r.rmse:.4f} | {r.spearman:.3f} |")
        lines.append("")

    table(iscas, "ISCAS-85 (held out from training)")
    table(synth, "Larger generated circuits, 1500-3500 gates (training used 80-900)")

    per_circ = df.groupby(["circuit", "model"]).mae.mean().unstack()
    per_circ = per_circ[[m for m in order if m in per_circ.columns]]
    lines.extend(["## MAE per circuit (mean over seeds)", "", per_circ.round(4).to_markdown(), ""])
    lines.extend(["## Circuit reliability R(eps)", "",
                  "Every gate flips independently with probability eps; R = P(all outputs correct).",
                  "R_monte_carlo simulates multiple simultaneous faults; the other columns plug "
                  "predicted EPP into the single-fault approximation prod(1 - eps * EPP).", "",
                  rel.round(5).to_markdown(index=False), ""])
    lines.extend(["## Speed", "", timing.round(4).to_markdown(index=False), ""])
    (res / "summary.md").write_text("\n".join(lines))


def make_figures(test, preds, df, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iscas = [g for g in test if g["name"].startswith("c")]
    show = max(iscas or test, key=lambda g: len(g["y"]))
    m = show["x"][:, OUT_COL] < 0.5
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, name, title in [(axes[0], "cop", "COP (analytical)"), (axes[1], "gnn_cop", "GNN + COP")]:
        p = np.mean(preds[(name, show["name"])], axis=0)
        ax.scatter(show["y"][m], p[m], s=4, alpha=0.4)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        mae = np.abs(p[m] - show["y"][m]).mean()
        ax.set_title(f"{title}\n{show['name']}: MAE {mae:.4f}")
        ax.set_xlabel("Monte Carlo EPP")
    axes[0].set_ylabel("predicted EPP")
    fig.tight_layout()
    fig.savefig(res / "scatter_largest_iscas.png", dpi=150)
    plt.close(fig)

    per = df.groupby(["circuit", "model"]).mae.mean().unstack()
    per = per.loc[[c for c in per.index if c.startswith("c")] or list(per.index)]
    cols = [c for c in ["cop", "mlp_cop", "gnn_struct", "gnn_cop"] if c in per.columns]
    ax = per[cols].plot.bar(figsize=(10, 4))
    ax.set_ylabel("MAE vs Monte Carlo EPP")
    ax.set_title("Node error-propagation probability on ISCAS-85")
    plt.tight_layout()
    plt.savefig(res / "mae_per_circuit.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    main()
