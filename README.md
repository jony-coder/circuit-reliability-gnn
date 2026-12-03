# Explainable GNNs for Circuit Reliability Analysis

Predict how likely a transient fault at each gate is to corrupt a circuit's outputs, with a graph neural network instead of Monte Carlo fault simulation. Then explain each prediction with Integrated Gradients, and test whether those explanations are faithful.

## Problem

Soft errors and aging-induced faults make reliability analysis part of circuit design. The standard tools are slow or approximate:

* **Monte Carlo fault injection** is accurate, but each gate's fault has to be simulated over thousands of input vectors. Cost grows quickly with circuit size.
* **Analytical methods** such as COP testability measures (Brglez, 1984) are instant. They assume signals are independent, which fails wherever reconvergent fanout makes signals correlated.

This project asks whether a GNN that reads the netlist as a graph can get close to Monte Carlo accuracy at a fraction of the cost. It also asks whether we can see *why* it flags a gate as critical.

## What is predicted

For every node *v*, the label is the **error-propagation probability (EPP)**: the probability that a single bit flip at *v* changes at least one primary output, under uniformly random inputs. This combines logical masking along every path from *v* to the outputs.

The node predictions also give a circuit-level estimate. If every gate fails independently with probability ε, then

    R(ε) ≈ Π_g (1 − ε · EPP_g)

This is compared with a multi-fault Monte Carlo simulation of R(ε).

## Method

| Part | What it does | File |
|---|---|---|
| Netlist parser | Reads ISCAS-85 `.bench` files into a topologically ordered graph | `crgnn/bench.py` |
| Fault simulator | Bit-parallel logic simulation (64 vectors per machine word). Injects a flip at each node and re-simulates only its fanout cone. | `crgnn/simulate.py` |
| Analytical baseline | COP signal probabilities and observabilities | `crgnn/analytical.py` |
| Training data (random) | Random layered DAGs with ISCAS-like depth, output counts and gate mix | `crgnn/synthetic.py` |
| Training data (structured) | Random compositions of real datapath blocks (adders, array multipliers, comparators, ECC decoders, mux trees, ALUs, decoders), chained on each other's outputs, each in AND/OR/XOR or NAND-only style. Arithmetic is verified by tests. | `crgnn/structured.py` |
| Model | Directed message passing in plain PyTorch. Fanin and fanout messages are aggregated separately, because signal probability flows forward and observability flows backward. Optional residual on the COP estimate in logit space. | `crgnn/model.py` |
| Explanations | Integrated Gradients over all node features, a completeness check, and a deletion test against random nodes from the receptive field | `crgnn/explain.py` |

### Why structured training circuits

A first run trained only on random DAGs. On those, COP is already accurate (MAE 0.025), so the GNN had little to learn. On ISCAS-85, COP's error was about 6× larger (MAE 0.143, and 0.45 on the c6288 multiplier), and it systematically *underestimated* error propagation. The GNN did not transfer.

Real netlists are built from arithmetic and coding blocks with dense reconvergent fanout, which random DAGs lack. On the structured generator, COP shows the same failure as on ISCAS: MAE 0.086, and it underestimates on average. That gives the model the patterns it needs to learn.

### Experimental design

* **Train on generated circuits, test on ISCAS-85.** The benchmark circuits are never seen during training, so test results measure transfer to real netlists.
* **Size generalisation.** Training circuits have 80–900 gates. A second test set has random circuits with 1,500–3,500 gates.
* **Models compared:** COP (analytical), `mlp_cop` (per-node MLP, no message passing), `gnn_struct` (GNN on structural features only) and `gnn_cop` (GNN that corrects COP).
* Three training seeds. Primary outputs are excluded from the metrics, because their EPP is 1 by definition.
* Tests check the simulator and COP against brute-force enumeration of all inputs.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                               # simulator, COP and model checks (~30 s)
python scripts/download_iscas85.py      # ISCAS-85 netlists into data/bench/
python run_experiments.py --quick       # smoke test, a few minutes
python run_experiments.py               # Exp. A: generated circuits only -> all of ISCAS-85
python run_experiments.py --out results_split \
    --iscas-train c17 c432 c499 c880 c1355 c1908   # Exp. B: + small ISCAS -> test on the 5 largest
python explain_predictions.py --circuit c880 --targets 50   # add --results results_split for Exp. B
```

On Apple Silicon you can add `--device mps` to `run_experiments.py`. The models are small, so CPU is usually just as fast.

Outputs in `results/`:

* `summary.md`: MAE, RMSE and Spearman per model, MAE per circuit, circuit reliability R(ε) and speed-up over Monte Carlo
* `scatter_largest_iscas.png`, `mae_per_circuit.png`
* `explain_<circuit>.png` and `.csv`: feature importance, the deletion test, and IG completeness gaps

## Interactive demo

![Explain tab: deletion test on a held-out c7552 gate](docs/demo_explain_metrics.png)

![Explain tab: attribution over the receptive field and per feature](docs/demo_explain_attribution.png)

*Explain tab on c7552 (held out from training). For gate 2345 the GNN predicts EPP 0.500 (Monte Carlo: 0.762, so the prediction itself is too low). Removing the 5 neighbouring gates ranked highest by Integrated Gradients changes the prediction by 0.099, versus 0.0006 for 5 random neighbours. The feature panel shows the prediction is pushed down mainly by the NAND gate type and fan-in, and up by the signal probability (COP C1) and logic level.*

The app needs a trained model in `results_split/` (included in this repository) or `results/`:

```bash
streamlit run app.py
```

It covers a per-gate risk map for any ISCAS circuit, an uploaded `.bench` file or a generated one; GNN vs COP vs Monte Carlo accuracy; circuit reliability over a range of fault rates; and an Integrated Gradients explanation with a live deletion test for any gate.

## Results

Node-level MAE against Monte Carlo EPP (4,096 vectors), excluding primary outputs, averaged over circuits and 3 seeds. Full tables: `results/summary.md` and `results_split/summary.md`.

### Exp. B: train on generated circuits + small ISCAS (c17–c1908), test on the large ISCAS circuits

| Circuit | Gates | COP | MLP + COP | GNN (structure only) | **GNN + COP** |
|---|---|---|---|---|---|
| c2670 | 1,193 | 0.135 | 0.112 | 0.158 | **0.100** |
| c3540 | 1,669 | 0.120 | 0.093 | 0.122 | **0.084** |
| c5315 | 2,307 | 0.117 | 0.099 | 0.161 | **0.086** |
| c7552 | 3,512 | 0.193 | 0.138 | 0.164 | **0.129** |
| c6288 (16×16 multiplier) | 2,416 | 0.445 | 0.452 | **0.309** | 0.503 |

* On the four non-multiplier circuits, GNN + COP lowers the MAE from **0.141 to 0.100 (−29%)**. Seed-to-seed spread is ±0.003.
* **Circuit reliability at ε = 10⁻³** (true value from multi-fault Monte Carlo):

| Circuit | Monte Carlo R | COP | GNN + COP |
|---|---|---|---|
| c2670 | 0.636 | 0.725 | **0.676** |
| c3540 | 0.611 | 0.717 | **0.655** |
| c5315 | 0.460 | 0.546 | **0.482** |
| c7552 | 0.256 | 0.450 | **0.336** |

* **c6288 is a failure case.** It is a 124-level array multiplier. An 8-layer GNN sees only 8 gates in each direction, so it cannot capture the long reconvergent carry paths. The residual-on-COP model makes COP's underestimate worse.

### Exp. A: train on generated circuits only

* On larger held-out *generated* circuits (1,500–3,500 gates, about 4× the training size), GNN + COP cuts COP's error by about 3×: MAE 0.095 → 0.032, Spearman 0.90 → 0.96.
* On ISCAS-85, it only matches COP (0.153 vs 0.143, dominated by c6288). Generated datapath circuits capture part of the gap. Adding a few real benchmark circuits is what made the model transfer.
* In an earlier pilot trained on random DAGs only, the GNN did not improve on COP on ISCAS either (0.157 vs 0.143). That led to the structured generator.

### Speed

GNN inference takes 3–8 ms per circuit: **20–320× faster** than 4,096-vector Monte Carlo on the large ISCAS circuits, and up to about 1,100× on generated circuits with deep fanout cones. The simulator is bit-parallel and only re-simulates fanout cones, so this is a deliberately strong baseline.

### Explanations (Integrated Gradients, c7552, held out)

50 random gates; IG with 32 steps against the training-mean reference; k = 5 nodes replaced by the reference; 30 random draws from the GNN's 8-hop receptive field.

| Deletion test | IG top-5: mean change in predicted EPP | Random 5 | IG better on |
|---|---|---|---|
| All nodes (explained gate may be in its own top 5) | 0.425 | 0.004 | 100% of gates |
| **Neighbours only (explained gate excluded)** | **0.082** (median 0.042) | **0.0014** (median 0.0009) | **98%** of gates |

* The explained gate was in its own IG top 5 for every gate. The model corrects each gate's own COP estimate, so its own features dominate. That makes the all-nodes test easy, and it is reported only for completeness.
* The **neighbours-only** test is the fair one. Removing the 5 neighbouring gates IG ranks highest changes the prediction about 60× more than removing 5 random neighbours. IG identifies the surrounding logic the GNN relies on, not only the gate itself.
* The attributions are numerically sound: the median completeness gap (sum of attributions vs. change in prediction) is 0.013.
* Feature share of |attribution|: COP observability 0.30, NAND type 0.14, log fan-out 0.12, AND type 0.09, OR type 0.07.

## Limitations

* The labels are Monte Carlo estimates (4,096 vectors by default), so they carry sampling noise of roughly ±0.008 at EPP = 0.5.
* Only logical masking is modelled. Electrical and latching-window masking, and aging physics (BTI, HCI), are out of scope.
* The circuit-level estimate uses a single-fault approximation. It drifts from multi-fault Monte Carlo as ε grows.
* Only combinational circuits are supported. ISCAS-89 sequential circuits would need flip-flop handling.

## Next steps

* Deeper receptive field for multipliers: more layers, virtual edges between each node and the outputs, or level-wise propagation as in DeepSeq-style models.

* RTL input: synthesise small Verilog designs to gate-level netlists with Yosys, and add a BLIF parser.
* Train on part of the ISCAS / EPFL benchmark suites and test on the rest.
* Physics-aware labels: gate-dependent fault rates from aging models.
