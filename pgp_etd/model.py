"""PGP-ETD neural encoder: per-source AFF + two-layer GCN (Eq. 16-17)."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    """Sparse graph convolution layer with explicit additive bias."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = torch.mm(x, self.weight)
        out = torch.sparse.mm(adj, support)
        return out + self.bias if self.bias is not None else out


class PGPETDModel(nn.Module):
    """PGP-ETD backbone integrating per-source AFF and a two-layer GCN.

    - AFF is a dimension-preserving one-layer Transformer encoder applied
      independently to each source entity with tensor shape ``(1, d_X)``,
      preventing cross-node attention across sources (31,472 parameters for
      ``d_X = 80`` with 5 heads of width 16).
    - Two-layer GCN maps ``d_X -> 16 -> 32`` with ReLU and dropout 0.5,
      followed by a ``32 -> 2`` linear classification head (1,906 parameters
      for ``d_X = 80``).
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 16,
        embedding_dim: int = 32,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        nhead = 5 if in_features % 5 == 0 else (4 if in_features % 4 == 0 else 1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_features,
            nhead=nhead,
            dim_feedforward=32,
            batch_first=True,
        )
        self.aff = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.gc1 = GCNLayer(in_features, hidden_dim, bias=True)
        self.gc2 = GCNLayer(hidden_dim, embedding_dim, bias=True)
        self.head = nn.Linear(embedding_dim, 2)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Per-source feature refinement with sequence length 1 (no cross-source attention)
        h = self.aff(x.unsqueeze(1)).squeeze(1)
        h = F.relu(self.gc1(h, adj))
        h = F.dropout(h, p=self.dropout, training=self.training)
        emb = self.gc2(h, adj)
        log_probs = F.log_softmax(self.head(emb), dim=1)
        return emb, log_probs
