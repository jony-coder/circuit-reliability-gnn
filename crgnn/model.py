"""Directed message-passing GNN for node-level reliability prediction (pure PyTorch).

Error propagation depends on both directions of the netlist: signal
probabilities flow forward from the inputs, and observability flows backward
from the outputs. Each layer therefore aggregates fanin and fanout messages
separately. With num_layers=0 the model is a per-node MLP baseline.
"""
from __future__ import annotations

import torch
from torch import nn


def mean_aggregate(msgs: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros(n, msgs.size(1), device=msgs.device, dtype=msgs.dtype)
    out.index_add_(0, index, msgs)
    cnt = torch.zeros(n, device=msgs.device, dtype=msgs.dtype)
    cnt.index_add_(0, index, torch.ones_like(index, dtype=msgs.dtype))
    return out / cnt.clamp(min=1.0).unsqueeze(-1)


class DirectedMPLayer(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.msg_fanin = nn.Linear(dim, dim)
        self.msg_fanout = nn.Linear(dim, dim)
        self.update = nn.Sequential(nn.Linear(3 * dim, dim), nn.ReLU(), nn.Dropout(dropout),
                                    nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]  # fanin -> gate
        n = h.size(0)
        from_fanins = mean_aggregate(self.msg_fanin(h)[src], dst, n)
        from_fanouts = mean_aggregate(self.msg_fanout(h)[dst], src, n)
        return self.norm(h + self.update(torch.cat([h, from_fanins, from_fanouts], dim=-1)))


class CircuitGNN(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, num_layers: int = 8, dropout: float = 0.0,
                 residual_on_cop: int | None = None):
        """residual_on_cop: feature column of COP observability. If given, the
        network predicts a correction in logit space on top of COP."""
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList([DirectedMPLayer(hidden, dropout) for _ in range(num_layers)])
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.residual_on_cop = residual_on_cop

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        for layer in self.layers:
            h = layer(h, edge_index)
        out = self.head(h).squeeze(-1)
        if self.residual_on_cop is not None:
            cop = x[:, self.residual_on_cop].clamp(1e-4, 1 - 1e-4)
            out = out + torch.logit(cop)
        return torch.sigmoid(out)
