"""Dynamic graph CNN (EdgeConv), ParticleNet-style."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from sndclf.models.layers import ClassifierHead, EdgeConvBlock, HitEncoder, mean_max_pool


class DGCNNClassifier(nn.Module):
    def __init__(self, dims, dim: int = 128, k: int = 16, n_layers: int = 4, dropout: float = 0.1,
                 head_hidden: int = 256, head_layers: int = 2, use_event_features: bool = True):
        super().__init__()
        self.use_event_features = use_event_features
        self.encoder = HitEncoder(dims.cont_dim, dims.cat_sizes, dim)
        self.blocks = nn.ModuleList(EdgeConvBlock(dim, k, dropout=dropout) for _ in range(n_layers))
        # multi-scale: concatenate the output of every block before pooling
        self.fuse = nn.Sequential(nn.Linear(dim * n_layers, 2 * dim), nn.LayerNorm(2 * dim), nn.GELU())
        self.head = ClassifierHead(4 * dim, dims.n_classes, head_hidden, head_layers, dropout,
                                   event_dim=dims.event_dim if use_event_features else 0)

    @property
    def inputs(self):
        return ("points", "event") if self.use_event_features else ("points",)

    def forward(self, batch) -> Tensor:
        mask = batch["mask"]
        h = self.encoder(batch["cont"], batch["cat"])
        outputs = []
        for block in self.blocks:
            h = block(h, mask)
            outputs.append(h)
        h = self.fuse(torch.cat(outputs, dim=-1))
        return self.head(mean_max_pool(h, mask), batch.get("event"))
