"""Training, prediction and metrics."""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .features import ALL_FEATURES, feature_columns
from .model import CircuitGNN


@dataclass
class Config:
    name: str
    num_layers: int = 8
    hidden: int = 64
    use_cop: bool = True
    residual_on_cop: bool = True
    epochs: int = 120
    lr: float = 2e-3
    weight_decay: float = 1e-5
    batch_graphs: int = 8
    patience: int = 25


def graph_tensors(g: dict, use_cop: bool, device: str = "cpu"):
    cols = feature_columns(use_cop)
    x = torch.tensor(g["x"][:, cols], dtype=torch.float32, device=device)
    ei = torch.tensor(g["edge_index"], dtype=torch.long, device=device)
    y = torch.tensor(g["y"], dtype=torch.float32, device=device)
    is_out = g["x"][:, ALL_FEATURES.index("is_output")] > 0.5
    mask = torch.tensor(~is_out, device=device)  # outputs are trivially EPP = 1
    return x, ei, y, mask


def collate(items):
    """Merge several graphs into one disconnected graph."""
    xs, eis, ys, ms, off = [], [], [], [], 0
    for x, ei, y, m in items:
        xs.append(x)
        eis.append(ei + off)
        ys.append(y)
        ms.append(m)
        off += x.size(0)
    return torch.cat(xs), torch.cat(eis, dim=1), torch.cat(ys), torch.cat(ms)


def build_model(cfg: Config) -> CircuitGNN:
    cols = feature_columns(cfg.use_cop)
    res_col = None
    if cfg.use_cop and cfg.residual_on_cop:
        res_col = cols.index(ALL_FEATURES.index("cop_observability"))
    return CircuitGNN(len(cols), cfg.hidden, cfg.num_layers, residual_on_cop=res_col)


@torch.no_grad()
def predict(model: CircuitGNN, g: dict, use_cop: bool, device: str = "cpu") -> tuple[np.ndarray, float]:
    model.eval()
    x, ei, _, _ = graph_tensors(g, use_cop, device)
    t0 = time.perf_counter()
    p = model(x, ei)
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()
    return p.cpu().numpy(), time.perf_counter() - t0


def masked_mae(model, graphs, use_cop, device) -> float:
    errs = []
    for g in graphs:
        p, _ = predict(model, g, use_cop, device)
        m = g["x"][:, ALL_FEATURES.index("is_output")] < 0.5
        errs.append(np.abs(p[m] - g["y"][m]))
    return float(np.concatenate(errs).mean())


def train_model(cfg: Config, train_graphs: list[dict], val_graphs: list[dict], seed: int,
                device: str = "cpu", verbose: bool = True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    data = [graph_tensors(g, cfg.use_cop, device) for g in train_graphs]
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(data))
        losses = []
        for i in range(0, len(order), cfg.batch_graphs):
            x, ei, y, m = collate([data[j] for j in order[i:i + cfg.batch_graphs]])
            loss = torch.mean((model(x, ei)[m] - y[m]) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        val = masked_mae(model, val_graphs, cfg.use_cop, device)
        history.append({"epoch": epoch, "train_mse": float(np.mean(losses)), "val_mae": val})
        if val < best - 1e-5:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if verbose and (epoch % 10 == 0 or epoch == cfg.epochs - 1):
            print(f"  [{cfg.name} seed {seed}] epoch {epoch:3d}  train MSE {np.mean(losses):.5f}  "
                  f"val MAE {val:.4f}  (best {best:.4f})", flush=True)
        if bad >= cfg.patience:
            if verbose:
                print(f"  early stop at epoch {epoch}", flush=True)
            break
    model.load_state_dict(best_state)
    return model, history


def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    def ranks(a):
        r = np.empty(len(a))
        r[np.argsort(a, kind="stable")] = np.arange(len(a))
        return r
    if len(y) < 3 or np.std(y) == 0 or np.std(p) == 0:
        pear = spear = float("nan")
    else:
        pear = float(np.corrcoef(y, p)[0, 1])
        spear = float(np.corrcoef(ranks(y), ranks(p))[0, 1])
    return {"mae": float(np.mean(np.abs(y - p))), "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "max_err": float(np.max(np.abs(y - p))), "pearson": pear, "spearman": spear}


def save_checkpoint(path, model, cfg: Config, feature_mean: np.ndarray):
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg),
                "feature_mean": feature_mean}, path)


def load_checkpoint(path, device: str = "cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**ck["config"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg, ck["feature_mean"]
