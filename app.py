"""Interactive demo: explainable GNN reliability analysis of logic circuits.

    streamlit run app.py
"""
from __future__ import annotations

import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from crgnn.analytical import observability, signal_probability
from crgnn.bench import parse_bench
from crgnn.demo import circuit_to_bench, edge_table, error_metrics, node_table, training_iscas
from crgnn.explain import deletion_test, integrated_gradients, receptive_field
from crgnn.features import ALL_FEATURES, feature_columns, node_features
from crgnn.simulate import circuit_reliability_mc, error_propagation_probability, reliability_from_epp
from crgnn.structured import structured_circuit
from crgnn.synthetic import layered_circuit
from crgnn.train import load_checkpoint

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "data" / "bench"
alt.data_transformers.disable_max_rows()
st.set_page_config(page_title="Circuit Reliability GNN", page_icon="⚡", layout="wide")

QUANTITIES = {
    "GNN prediction": "gnn",
    "Monte Carlo (ground truth)": "mc",
    "COP (analytical)": "cop",
    "GNN error |GNN − MC|": "gnn_err",
    "COP error |COP − MC|": "cop_err",
}


# ---------------------------------------------------------------- cached work
@st.cache_resource
def get_model(results_dir: str):
    model, cfg, feature_mean = load_checkpoint(Path(results_dir) / "gnn_cop.pt")
    return model, cfg, feature_mean


@st.cache_data(show_spinner="Parsing circuit and computing COP + GNN ...")
def analyse(bench_text: str, name: str, results_dir: str) -> dict:
    c = parse_bench(bench_text, name)
    model, cfg, _ = get_model(results_dir)
    t0 = time.perf_counter()
    p1 = signal_probability(c)
    cop = observability(c, p1)
    cop_s = time.perf_counter() - t0
    feats = node_features(c)
    x = torch.tensor(feats[:, feature_columns(cfg.use_cop)])
    ei = torch.tensor(c.edge_index())
    with torch.no_grad():
        model(x, ei)  # warm-up
        t0 = time.perf_counter()
        gnn = model(x, ei).numpy()
        gnn_s = time.perf_counter() - t0
    return {"cop": cop, "gnn": gnn, "cop_s": cop_s, "gnn_s": gnn_s, "features": feats}


@st.cache_data(show_spinner="Running Monte Carlo fault injection on every gate ...")
def monte_carlo(bench_text: str, name: str, words: int) -> tuple[np.ndarray, float]:
    c = parse_bench(bench_text, name)
    t0 = time.perf_counter()
    epp = error_propagation_probability(c, words=words, seed=0)
    return epp, time.perf_counter() - t0


@st.cache_data(show_spinner="Simulating random multi-fault runs ...")
def multi_fault_reliability(bench_text: str, name: str, eps: float) -> float:
    return circuit_reliability_mc(parse_bench(bench_text, name), eps, words=256, seed=7)


# ---------------------------------------------------------------- charts
def risk_map(nodes: pd.DataFrame, edges: pd.DataFrame | None, value: str, title: str,
             highlight: pd.DataFrame | None = None, height: int = 520):
    size = 70 if len(nodes) < 200 else 25 if len(nodes) < 1500 else 10
    tooltip = ["node", "type", "level", "fanout"] + [
        alt.Tooltip(f"{k}:Q", format=".3f") for k in ["gnn", "cop", "mc"] if k in nodes]
    domain = [0, 1] if not value.endswith("_err") else [0, max(0.3, float(nodes[value].max()))]
    base = alt.Chart(nodes).mark_circle(size=size, opacity=0.9).encode(
        x=alt.X("x:Q", title="logic level (inputs → outputs)"),
        y=alt.Y("y:Q", axis=None),
        color=alt.Color(f"{value}:Q", title=title,
                        scale=alt.Scale(scheme="inferno", domain=domain, reverse=True)),
        tooltip=tooltip)
    layers = []
    if edges is not None:
        layers.append(alt.Chart(edges).mark_rule(opacity=0.12, color="gray").encode(
            x="x:Q", y="y:Q", x2="x2:Q", y2="y2:Q"))
    layers.append(base)
    if highlight is not None and len(highlight):
        layers.append(alt.Chart(highlight).mark_point(size=size * 4, strokeWidth=2.5, filled=False)
                      .encode(x="x:Q", y="y:Q",
                              color=alt.Color("role:N", scale=alt.Scale(
                                  domain=["explained gate", "top IG nodes"],
                                  range=["#1f77b4", "#2ca02c"]), title=""),
                              tooltip=["node", "type", "role"]))
    chart = alt.layer(*layers).properties(height=height).interactive()
    return chart.resolve_scale(color="independent") if highlight is not None else chart


def parity_chart(df: pd.DataFrame, col: str, label: str):
    pts = alt.Chart(df).mark_circle(size=18, opacity=0.45).encode(
        x=alt.X("mc:Q", title="Monte Carlo EPP", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y(f"{col}:Q", title=f"{label} EPP", scale=alt.Scale(domain=[0, 1])),
        tooltip=["node", "type", alt.Tooltip("mc:Q", format=".3f"),
                 alt.Tooltip(f"{col}:Q", format=".3f")])
    line = alt.Chart(pd.DataFrame({"a": [0, 1]})).mark_line(color="black", strokeDash=[4, 4]).encode(
        x="a:Q", y="a:Q")
    return (line + pts).properties(height=330, title=label)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚡ Circuit Reliability GNN")
runs = sorted(p.name for p in ROOT.iterdir() if (p / "gnn_cop.pt").exists())
if not runs:
    st.error("No trained model found. Run `python run_experiments.py` first "
             "(it saves results/gnn_cop.pt).")
    st.stop()
default_run = runs.index("results_split") if "results_split" in runs else 0
run = st.sidebar.selectbox("Trained model (results folder)", runs, index=default_run)
results_dir = str(ROOT / run)
trained_on = training_iscas(Path(results_dir))

source = st.sidebar.radio("Circuit", ["ISCAS-85 benchmark", "Generate a circuit", "Upload .bench"])
if source == "ISCAS-85 benchmark":
    files = sorted(BENCH_DIR.glob("*.bench"), key=lambda p: (len(p.stem), p.stem))
    names = [f.stem for f in files]
    label = {n: f"{n}  (seen in training)" if n in trained_on else n for n in names}
    pick = st.sidebar.selectbox("Benchmark", names, index=names.index("c880") if "c880" in names else 0,
                                format_func=label.get)
    name, bench_text = pick, (BENCH_DIR / f"{pick}.bench").read_text()
elif source == "Generate a circuit":
    kind = st.sidebar.selectbox("Generator", ["Datapath blocks (adders, multipliers, ECC ...)",
                                              "Random layered DAG"])
    gates = st.sidebar.slider("Approximate gates", 50, 2000, 300, step=50)
    seed = st.sidebar.number_input("Seed", 0, 10_000, 1)
    rng = np.random.default_rng(int(seed))
    if kind.startswith("Datapath"):
        c_gen = structured_circuit(rng, gates, name=f"generated_{seed}")
    else:
        c_gen = layered_circuit(max(6, gates // 8), gates, max(6, int(1.5 * np.sqrt(gates))), rng,
                                name=f"generated_{seed}")
    name, bench_text = c_gen.name, circuit_to_bench(c_gen)
else:
    up = st.sidebar.file_uploader("ISCAS-style .bench netlist (combinational)", type=["bench", "txt"])
    if up is None:
        st.info("Upload a .bench file in the sidebar, or pick a benchmark.")
        st.stop()
    name, bench_text = Path(up.name).stem, up.getvalue().decode("utf-8", errors="replace")

run_mc = st.sidebar.checkbox("Compute Monte Carlo ground truth", value=True,
                             help="Simulates a bit flip at every gate over random input vectors.")
words = st.sidebar.select_slider("Monte Carlo vectors", options=[1024, 2048, 4096, 8192, 16384],
                                 value=4096) // 64

# ---------------------------------------------------------------- analysis
try:
    circuit = parse_bench(bench_text, name)
except ValueError as e:
    st.error(f"Could not read this netlist: {e}")
    st.stop()
res = analyse(bench_text, name, results_dir)
mc, mc_s = monte_carlo(bench_text, name, words) if run_mc else (None, None)

nodes = node_table(circuit, gnn=res["gnn"], cop=res["cop"], mc=mc)
if mc is not None:
    nodes["gnn_err"] = (nodes.gnn - nodes.mc).abs()
    nodes["cop_err"] = (nodes.cop - nodes.mc).abs()
edges = edge_table(circuit, nodes) if circuit.edge_index().shape[1] <= 6000 else None
inner = ~nodes.is_output.values  # outputs have EPP = 1 by definition

st.title(f"Reliability analysis of `{name}`")
if name in trained_on:
    st.warning(f"`{name}` was part of this model's training set, so its accuracy here is not a "
               f"fair test. Held-out ISCAS circuits for this model: "
               f"{', '.join(n for n in ['c2670', 'c3540', 'c5315', 'c6288', 'c7552'] if n not in trained_on)}.")
cols = st.columns(5)
cols[0].metric("Gates", f"{circuit.n_gates:,}")
cols[1].metric("Inputs / outputs", f"{len(circuit.inputs)} / {len(circuit.outputs)}")
cols[2].metric("Logic depth", int(circuit.levels().max()))
cols[3].metric("GNN inference", f"{res['gnn_s'] * 1000:.1f} ms")
if mc is not None:
    cols[4].metric("Monte Carlo", f"{mc_s:.2f} s", f"GNN is {mc_s / res['gnn_s']:,.0f}× faster",
                   delta_color="off")

tab_map, tab_acc, tab_rel, tab_xai, tab_about = st.tabs(
    ["🗺️ Risk map", "🎯 Accuracy", "🛡️ Circuit reliability", "🔍 Explain a gate", "ℹ️ About"])

# ---- risk map
with tab_map:
    options = [k for k, v in QUANTITIES.items() if v in nodes]
    shown = st.radio("Colour gates by", options, horizontal=True)
    st.caption("Each dot is a gate; colour = probability that a bit flip there reaches an output "
               "(error-propagation probability, EPP). Hover for details, scroll to zoom.")
    st.altair_chart(risk_map(nodes, edges, QUANTITIES[shown], "EPP" if "error" not in shown else "error"),
                    width="stretch")
    if edges is None:
        st.caption("Wires hidden for circuits with more than 6,000 connections.")
    st.subheader("Most critical gates (highest predicted EPP, outputs excluded)")
    show_cols = ["node", "type", "level", "fanout", "gnn", "cop"] + (["mc"] if mc is not None else [])
    st.dataframe(nodes[inner & (nodes.type != "INPUT")].sort_values("gnn", ascending=False)[show_cols]
                 .head(15).rename(columns={"gnn": "GNN", "cop": "COP", "mc": "Monte Carlo"})
                 .style.format(precision=3), hide_index=True, width="stretch")

# ---- accuracy
with tab_acc:
    if mc is None:
        st.info("Enable Monte Carlo ground truth in the sidebar to compare accuracy.")
    else:
        m_cop = error_metrics(mc, res["cop"], inner)
        m_gnn = error_metrics(mc, res["gnn"], inner)
        c1, c2, c3 = st.columns(3)
        c1.metric("COP mean abs. error", f"{m_cop['MAE']:.4f}")
        c2.metric("GNN mean abs. error", f"{m_gnn['MAE']:.4f}",
                  f"{(m_gnn['MAE'] / m_cop['MAE'] - 1) * 100:+.0f}% vs COP", delta_color="inverse")
        c3.metric("Monte Carlo noise (1 s.d. at EPP 0.5)", f"±{0.5 / np.sqrt(64 * words):.4f}")
        st.dataframe(pd.DataFrame({"COP (analytical)": m_cop, "GNN + COP": m_gnn}).T
                     .style.format(precision=4), width="stretch")
        sub = nodes[inner]
        a, b = st.columns(2)
        a.altair_chart(parity_chart(sub, "cop", "COP"), width="stretch")
        b.altair_chart(parity_chart(sub, "gnn", "GNN + COP"), width="stretch")
        st.caption("Points on the dashed line are perfect predictions. Points below it are gates whose "
                   "risk is underestimated.")

# ---- circuit reliability
with tab_rel:
    st.markdown("If every gate flips independently with probability **ε**, what is the chance "
                "that **all outputs are still correct**? Node EPPs give a fast estimate: "
                "R(ε) ≈ ∏ (1 − ε · EPP).")
    eps = st.select_slider("Gate fault probability ε",
                           options=[1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2], value=1e-3,
                           format_func=lambda e: f"{e:.0e}")
    vals = {"COP": reliability_from_epp(circuit, res["cop"], eps),
            "GNN + COP": reliability_from_epp(circuit, res["gnn"], eps)}
    if mc is not None:
        vals["Monte Carlo EPP"] = reliability_from_epp(circuit, mc, eps)
    cols = st.columns(len(vals) + 1)
    for col, (k, v) in zip(cols, vals.items()):
        col.metric(f"R from {k}", f"{v:.4f}")
    if cols[-1].button("Run multi-fault simulation"):
        r = multi_fault_reliability(bench_text, name, eps)
        cols[-1].metric("Simulated R (ground truth)", f"{r:.4f}")
    grid = np.logspace(-5, -2, 40)
    curves = pd.DataFrame([{"ε": e, "estimate": k, "R": reliability_from_epp(circuit, v, e)}
                           for k, v in [("COP", res["cop"]), ("GNN + COP", res["gnn"])]
                           + ([("Monte Carlo EPP", mc)] if mc is not None else []) for e in grid])
    st.altair_chart(alt.Chart(curves).mark_line().encode(
        x=alt.X("ε:Q", scale=alt.Scale(type="log"), title="gate fault probability ε"),
        y=alt.Y("R:Q", title="P(all outputs correct)"), color="estimate:N")
        .properties(height=320), width="stretch")

# ---- explain a gate
with tab_xai:
    model, cfg, feature_mean = get_model(results_dir)
    fcols = feature_columns(cfg.use_cop)
    gates = nodes[inner & (nodes.type != "INPUT")].sort_values("gnn", ascending=False)
    if gates.empty:
        st.info("This circuit has no internal gates to explain.")
    else:
        st.markdown("Integrated Gradients attributes one gate's predicted EPP to the features of every "
                    "node. The **deletion test** then checks the explanation: replacing the top-k "
                    "attributed nodes should change the prediction more than replacing k random nodes "
                    "from the gate's receptive field.")
        c1, c2, c3 = st.columns([2, 1, 1])
        gate_list = gates.node.tolist()
        mid = int(np.argmin(np.abs(gates.gnn.values - 0.5)))  # most uncertain gate
        target_name = c1.selectbox("Gate to explain (sorted by predicted EPP; default = closest to 0.5)",
                                   gate_list, index=mid)
        k = c2.slider("k (nodes removed)", 1, 15, 5)
        steps = c3.slider("IG steps", 8, 64, 32, step=8)
        if st.button("Explain this gate", type="primary"):
            t = circuit.names.index(target_name)
            x = torch.tensor(res["features"][:, fcols])
            ei = torch.tensor(circuit.edge_index())
            ref = torch.tensor(feature_mean[fcols], dtype=torch.float32)
            with st.spinner("Computing Integrated Gradients ..."):
                attr, gap = integrated_gradients(model, x, ei, t, ref, steps)
                a = attr.numpy()
                node_score = np.abs(a).sum(axis=1)
                hops = max(cfg.num_layers, 1)
                dt = deletion_test(model, x, ei, t, node_score, ref, hops=hops, k=k, n_random=30)
            if res["gnn"][t] > 0.98 or res["gnn"][t] < 0.02:
                st.info("This gate's prediction is saturated (close to 0 or 1), so small input changes "
                        "barely move it and the deletion test has little to measure. Gates with "
                        "predicted EPP near 0.5 give more informative explanations.")
            m = st.columns(4)
            m[0].metric("Predicted EPP", f"{res['gnn'][t]:.3f}",
                        None if mc is None else f"Monte Carlo {mc[t]:.3f}", delta_color="off")
            for col, tag, label in [(m[1], "all", "all nodes"), (m[2], "nbr", "neighbours only")]:
                if f"advantage_{tag}" in dt:
                    adv = dt[f"advantage_{tag}"]
                    col.metric(f"IG advantage ({label})", f"{adv:+.4f}",
                               f"IG {dt[f'ig_change_{tag}']:.4f} vs random {dt[f'random_change_{tag}']:.4f}",
                               delta_color="off")
            m[3].metric("Explained gate in IG top-k", "yes" if dt["target_in_ig_topk"] else "no")
            st.caption("'All nodes' can include the explained gate itself, which the model leans on "
                       "heavily (it corrects that gate's own COP estimate). 'Neighbours only' excludes "
                       "it and is the stricter test.")
            st.caption(f"Completeness gap (sum of attributions vs. prediction change): {gap:.4f}. "
                       f"Receptive field: {dt['field_size']} nodes within {hops} hops.")

            left, right = st.columns([3, 2])
            field = receptive_field(circuit.edge_index(), circuit.n, t, hops)
            sub = nodes.iloc[field].copy()
            nbr = field[field != t]
            scale = max(node_score[nbr].max() if len(nbr) else 0.0, 1e-12)
            sub["attribution"] = np.clip(node_score[field] / scale, 0, 1)  # neighbours span 0-1
            top = np.argsort(-node_score)[:k]
            hl = pd.concat([nodes.iloc[[t]].assign(role="explained gate"),
                            nodes.iloc[top].assign(role="top IG nodes")])
            sub_edges = None
            if edges is not None:
                keep = set(field.tolist())
                ei_np = circuit.edge_index()
                mask_e = [s in keep and d in keep for s, d in ei_np.T]
                sub_edges = edges[np.array(mask_e)]
            left.altair_chart(risk_map(sub.rename(columns={"attribution": "attr"}), sub_edges, "attr",
                                       "|IG| / max neighbour", hl, height=420)
                              .properties(title="Receptive field coloured by attribution"),
                              width="stretch")
            feat = pd.DataFrame({"feature": [ALL_FEATURES[i] for i in fcols],
                                 "attribution": a.sum(axis=0)})
            right.altair_chart(alt.Chart(feat).mark_bar().encode(
                x=alt.X("attribution:Q", title="signed attribution (summed over nodes)"),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.condition("datum.attribution > 0", alt.value("#d62728"),
                                    alt.value("#1f77b4")))
                .properties(height=420, title="Which features drive the prediction"),
                width="stretch")
            st.dataframe(nodes.iloc[top][["node", "type", "level", "fanout", "gnn", "cop"]]
                         .assign(attribution=node_score[top]).style.format(precision=4),
                         hide_index=True, width="stretch")

# ---- about
with tab_about:
    st.markdown(f"""
**What is predicted?** For each gate, the *error-propagation probability* (EPP): the chance that a
single transient bit flip at that gate changes at least one primary output, under random inputs.

**Three ways to get it**
* **Monte Carlo fault injection**: flip the gate and re-simulate thousands of random inputs.
  Accurate, but the cost grows with circuit size.
* **COP (Brglez, 1984)**: closed-form and instant, but assumes signals are independent. It fails
  where reconvergent fanout correlates them.
* **GNN + COP**: a directed message-passing graph neural network (PyTorch) that reads the netlist
  and learns to correct COP. It was trained on Monte Carlo labels.

**This model**: `{run}`{f", trained on generated circuits + ISCAS {', '.join(trained_on)}" if trained_on else ", trained on generated circuits only"}.

**Known limitation**: on the 124-level c6288 multiplier, an 8-layer GNN cannot see the long carry
chains and does not beat COP.

Code and results: `README.md` in this repository.
""")
