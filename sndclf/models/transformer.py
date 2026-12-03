"""Hit-level transformer, optionally preceded by local EdgeConv blocks ("hybrid")."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from sndclf.models.layers import ClassifierHead, EdgeConvBlock, HitEncoder, masked_mean


class HitTransformer(nn.Module):
    def __init__(self, dims, dim: int = 128, heads: int = 8, n_layers: int = 6, ff_mult: int = 4,
                 dropout: float = 0.1, n_local: int = 0, k: int = 16, head_hidden: int = 256,
                 head_layers: int = 2, use_event_features: bool = True, grad_checkpoint: bool = False):
        super().__init__()
        self.use_event_features = use_event_features
        # Recompute each layer's attention during backprop instead of storing it: several times less
        # memory for about 30% more compute (for small GPUs such as a 16 GB Mac).
        self.grad_checkpoint = grad_checkpoint
        self.encoder = HitEncoder(dims.cont_dim, dims.cat_sizes, dim)
        self.local = nn.ModuleList(EdgeConvBlock(dim, k, dropout=dropout) for _ in range(n_local))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * ff_mult, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = ClassifierHead(2 * dim, dims.n_classes, head_hidden, head_layers, dropout,
                                   event_dim=dims.event_dim if use_event_features else 0)

    @property
    def inputs(self):
        return ("points", "event") if self.use_event_features else ("points",)

    def forward(self, batch) -> Tensor:
        mask = batch["mask"]
        h = self.encoder(batch["cont"], batch["cat"])
        for block in self.local:
            h = block(h, mask)
        B = h.size(0)
        h = torch.cat([self.cls.expand(B, -1, -1).to(h.dtype), h], dim=1)
        padding = torch.cat([mask.new_zeros(B, 1), ~mask], dim=1)  # True = ignore
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            for layer in self.transformer.layers:
                h = checkpoint(layer, h, None, padding, use_reentrant=False)
        else:
            h = self.transformer(h, src_key_padding_mask=padding)
        h = self.norm(h)
        pooled = torch.cat([h[:, 0], masked_mean(h[:, 1:], mask, 1)], dim=-1)
        return self.head(pooled, batch.get("event"))
