"""
models/gcn.py
Graph Convolutional Network for molecular property prediction.

Three architectures available:
  • GCNSolubility   — classic GCN (Kipf & Welling 2017)
  • GATSolubility   — Graph Attention Network
  • MPNNSolubility  — Message Passing Neural Network (edge-aware)

All output a single scalar (log-solubility).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv,
    GATConv,
    NNConv,
    global_mean_pool,
    global_add_pool,
    global_max_pool,
    BatchNorm,
)


# ── Readout helper ────────────────────────────────────────────────────────────
def readout(x, batch, mode="mean+max"):
    if mode == "mean":
        return global_mean_pool(x, batch)
    if mode == "max":
        return global_max_pool(x, batch)
    if mode == "sum":
        return global_add_pool(x, batch)
    # "mean+max"
    return torch.cat([global_mean_pool(x, batch),
                      global_max_pool(x, batch)], dim=-1)


# ── 1. Classic GCN ────────────────────────────────────────────────────────────
class GCNSolubility(nn.Module):
    """
    3-layer GCN with residual connections, batch-norm, dropout.
    Readout = mean + max pooling → MLP → scalar.
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        self.proj  = nn.ModuleList()

        for i in range(num_layers):
            inc = in_channels if i == 0 else hidden_channels
            self.convs.append(GCNConv(inc, hidden_channels))
            self.bns.append(BatchNorm(hidden_channels))
            if inc != hidden_channels:
                self.proj.append(nn.Linear(inc, hidden_channels, bias=False))
            else:
                self.proj.append(nn.Identity())

        # readout = mean + max  →  2 * hidden
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.SiLU(),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, x, edge_index, batch, **_):
        for conv, bn, proj in zip(self.convs, self.bns, self.proj):
            res = proj(x)
            x   = F.silu(bn(conv(x, edge_index)))
            x   = F.dropout(x, p=self.dropout, training=self.training)
            x   = x + res                                # residual

        out = readout(x, batch, mode="mean+max")
        return self.mlp(out)

    @property
    def name(self):
        return "GCN"


# ── 2. Graph Attention Network ────────────────────────────────────────────────
class GATSolubility(nn.Module):
    """
    3-layer GAT with multi-head attention.
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dropout = dropout
        self.heads   = heads

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        for i in range(num_layers):
            is_last = (i == num_layers - 1)
            inc     = in_channels if i == 0 else hidden_channels * heads
            out_h   = 1 if is_last else heads
            out_c   = hidden_channels

            self.convs.append(
                GATConv(inc, out_c, heads=out_h, concat=(not is_last),
                        dropout=dropout)
            )
            self.bns.append(
                BatchNorm(out_c * out_h if not is_last else out_c)
            )

        final_dim = hidden_channels
        self.mlp = nn.Sequential(
            nn.Linear(2 * final_dim, hidden_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.SiLU(),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, x, edge_index, batch, **_):
        for conv, bn in zip(self.convs, self.bns):
            x = F.elu(bn(conv(x, edge_index)))
            x = F.dropout(x, p=self.dropout, training=self.training)

        out = readout(x, batch, mode="mean+max")
        return self.mlp(out)

    @property
    def name(self):
        return "GAT"


# ── 3. MPNN (edge-conditioned) ────────────────────────────────────────────────
class MPNNSolubility(nn.Module):
    """
    Message Passing NN — uses edge features via NNConv.
    """
    def __init__(
        self,
        in_channels: int,
        edge_dim: int,
        hidden_channels: int = 64,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dropout = dropout

        self.node_embed = nn.Linear(in_channels, hidden_channels)

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        for _ in range(num_layers):
            # edge MLP: edge_dim → hidden*hidden
            edge_mlp = nn.Sequential(
                nn.Linear(edge_dim, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels * hidden_channels),
            )
            self.convs.append(NNConv(hidden_channels, hidden_channels, edge_mlp))
            self.bns.append(BatchNorm(hidden_channels))

        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.SiLU(),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, x, edge_index, edge_attr, batch, **_):
        x = F.silu(self.node_embed(x))
        for conv, bn in zip(self.convs, self.bns):
            x = F.silu(bn(conv(x, edge_index, edge_attr)))
            x = F.dropout(x, p=self.dropout, training=self.training)

        out = readout(x, batch, mode="mean+max")
        return self.mlp(out)

    @property
    def name(self):
        return "MPNN"


# ── Factory ────────────────────────────────────────────────────────────────────
def build_model(arch: str, in_channels: int, edge_dim: int, **kwargs):
    arch = arch.upper()
    if arch == "GCN":
        return GCNSolubility(in_channels, **kwargs)
    if arch == "GAT":
        return GATSolubility(in_channels, **kwargs)
    if arch == "MPNN":
        return MPNNSolubility(in_channels, edge_dim=edge_dim, **kwargs)
    raise ValueError(f"Unknown architecture: {arch}. Choose GCN / GAT / MPNN.")
