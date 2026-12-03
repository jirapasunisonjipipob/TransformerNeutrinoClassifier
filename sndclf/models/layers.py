"""Building blocks shared by the models.

Everything works on padded dense batches: ``x [B, N, F]`` plus a boolean
``mask [B, N]`` (True = real hit). This keeps the code pure PyTorch (no
torch_scatter / torch_cluster builds) and runs on CUDA, Apple MPS and CPU.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor, nn


# --------------------------------------------------------------------------- graph ops
@torch.no_grad()
def knn(coords: Tensor, mask: Tensor, k: int, exclude_self: bool = True) -> Tuple[Tensor, Tensor]:
    """k nearest neighbours of every point within its own event.

    Returns ``idx [B, N, k']`` and ``valid [B, N, k']`` with ``k' = min(k, N)``;
    ``valid`` is False for padded points and for events with fewer than k hits.
    """
    B, N, _ = coords.shape
    c = coords.float()
    dist = torch.cdist(c, c)
    dist = dist.masked_fill(~mask[:, None, :], float("inf"))
    if exclude_self:
        dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    d, idx = dist.topk(min(k, N), dim=-1, largest=False)
    valid = torch.isfinite(d) & mask[:, :, None]
    return idx, valid


def gather_neighbors(x: Tensor, idx: Tensor) -> Tensor:
    """``x [B, N, F]``, ``idx [B, N, k]`` -> ``[B, N, k, F]``."""
    batch = torch.arange(x.size(0), device=x.device).view(-1, 1, 1)
    return x[batch, idx]


def masked_mean(x: Tensor, mask: Tensor, dim: int) -> Tensor:
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(dim) / m.sum(dim).clamp(min=1)


def masked_max(x: Tensor, mask: Tensor, dim: int) -> Tensor:
    filled = x.masked_fill(~mask.unsqueeze(-1), torch.finfo(x.dtype).min)
    out = filled.amax(dim)
    return torch.where(mask.any(dim).unsqueeze(-1), out, torch.zeros_like(out))


def mean_max_pool(x: Tensor, mask: Tensor) -> Tensor:
    return torch.cat([masked_mean(x, mask, 1), masked_max(x, mask, 1)], dim=-1)


# --------------------------------------------------------------------------- encoders
class HitEncoder(nn.Module):
    """Continuous hit features -> MLP, plus learned embeddings of the categorical ids."""

    def __init__(self, cont_dim: int, cat_sizes: Sequence[int], dim: int):
        super().__init__()
        self.cont = nn.Sequential(nn.Linear(cont_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.embs = nn.ModuleList(nn.Embedding(n, dim) for n in cat_sizes)
        self.norm = nn.LayerNorm(dim)

    def forward(self, cont: Tensor, cat: Tensor) -> Tensor:
        h = self.cont(cont)
        for i, emb in enumerate(self.embs):
            h = h + emb(cat[..., i])
        return self.norm(h)


class EventEncoder(nn.Module):
    """Standardises the event-level feature vector and embeds it with an MLP."""

    def __init__(self, in_dim: int, dim: int, dropout: float = 0.1):
        super().__init__()
        self.register_buffer("mean", torch.zeros(in_dim))
        self.register_buffer("std", torch.ones(in_dim))
        self.net = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(dim, dim), nn.GELU())

    def set_norm(self, mean: Tensor, std: Tensor) -> None:
        self.mean.copy_(mean)
        self.std.copy_(std.clamp(min=1e-3))

    def forward(self, event: Tensor) -> Tensor:
        return self.net(((event - self.mean) / self.std).clamp(-10, 10))


class ClassifierHead(nn.Module):
    """[pooled hit representation | embedded event features] -> MLP -> logits."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 256, n_layers: int = 2,
                 dropout: float = 0.1, event_dim: int = 0, event_hidden: int = 64):
        super().__init__()
        self.event = EventEncoder(event_dim, event_hidden, dropout) if event_dim > 0 else None
        d = in_dim + (event_hidden if self.event is not None else 0)
        layers = []
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, n_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, pooled: Tensor, event: Optional[Tensor] = None) -> Tensor:
        if self.event is not None:
            pooled = torch.cat([pooled, self.event(event)], dim=-1)
        return self.mlp(pooled)


# --------------------------------------------------------------------------- pooling / blocks
class AttentionPool(nn.Module):
    """Pooling by multi-head attention: k learned seeds attend to the hits, the
    seeds attend to each other, one output seed reads them out. This is the dense
    equivalent of PyG's GraphMultisetTransformer used by the old model."""

    def __init__(self, dim: int, heads: int = 4, seeds: int = 5, dropout: float = 0.0):
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(1, seeds, dim) * dim ** -0.5)
        self.out_seed = nn.Parameter(torch.randn(1, 1, dim) * dim ** -0.5)
        self.pool = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mix = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.read = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        B = x.size(0)
        seeds = self.seeds.expand(B, -1, -1).contiguous()  # MPS fails on stride-0 queries
        h = self.norm1(seeds + self.pool(seeds, x, x, key_padding_mask=~mask, need_weights=False)[0])
        h = self.norm2(h + self.mix(h, h, h, need_weights=False)[0])
        h = h + self.ff(h)
        out = self.read(self.out_seed.expand(B, -1, -1).contiguous(), h, h, need_weights=False)[0]
        return out.squeeze(1)


class EdgeConvBlock(nn.Module):
    """EdgeConv (DGCNN) with a kNN graph rebuilt in the current feature space.

    Edge message MLP([x_i, x_j - x_i]) is computed as A x_i + B x_j to avoid
    materialising the concatenated edge features; messages are aggregated with
    max + mean and added back residually.
    """

    def __init__(self, dim: int, k: int = 16, hidden: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        hidden = hidden or dim
        self.k = k
        self.lin_i = nn.Linear(dim, hidden)
        self.lin_j = nn.Linear(dim, hidden, bias=False)
        self.edge = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.out = nn.Sequential(nn.Linear(2 * dim, dim), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        idx, valid = knn(x, mask, self.k, exclude_self=False)
        xj = self.lin_j(x)
        e = (self.lin_i(x) - xj).unsqueeze(2) + gather_neighbors(xj, idx)  # [B, N, k, hidden]
        e = self.edge(e)
        agg = torch.cat([masked_max(e, valid, 2), masked_mean(e, valid, 2)], dim=-1)
        return self.norm(x + self.out(agg))
