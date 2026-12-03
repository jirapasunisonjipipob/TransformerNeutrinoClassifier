"""GravNet family: the old base model and the old SNDShowerClassifier.

GravNet (Qasim et al. 2019) learns a low-dimensional space, connects each hit
to its k nearest neighbours there and aggregates distance-weighted messages.

Options reproduce the old project's ablation flags:

* ``directional``  add the DGN-style Z-directional aggregations (smooth_Z, deriv_Z)
* ``centrality``   append the forward centrality of every hit before pooling
* ``pooling``      ``mean`` (old base model) or ``attention`` (GMT-style, old full model)

The old "station centroid spread" block is now part of the standard hit
features (dist_plane_centroid, plane_std, plane_hit_frac), so every model gets it.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from sndclf.models.layers import (AttentionPool, ClassifierHead, HitEncoder, gather_neighbors, knn,
                                  masked_max, masked_mean)

STATION = 1  # column of the station id in batch["cat"]


class GravNetLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, space_dim: int, prop_dim: int, k: int,
                 directional: bool):
        super().__init__()
        self.k = k
        self.directional = directional
        self.lin_s = nn.Linear(in_dim, space_dim)
        self.lin_h = nn.Linear(in_dim, prop_dim)
        self.lin_skip = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_agg = nn.Linear((4 if directional else 2) * prop_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.ReLU()

    def forward(self, x: Tensor, z: Tensor, mask: Tensor):
        s, h = self.lin_s(x), self.lin_h(x)
        idx, valid = knn(s, mask, self.k)
        d2 = (gather_neighbors(s, idx) - s.unsqueeze(2)).pow(2).sum(-1)
        weight = torch.exp(-10.0 * d2) * valid
        msg = gather_neighbors(h, idx) * weight.unsqueeze(-1)              # [B, N, k, prop]
        aggs = [masked_mean(msg, valid, 2), masked_max(msg, valid, 2)]
        if self.directional:
            dz = (gather_neighbors(z.unsqueeze(-1), idx).squeeze(-1) - z.unsqueeze(-1)) * valid
            field = dz / (dz.abs().sum(-1, keepdim=True) + 1e-8)          # normalised z-field
            aggs += [masked_mean(msg * field.abs().unsqueeze(-1), valid, 2),
                     (msg * field.unsqueeze(-1)).sum(2)]
        out = self.lin_skip(x) + self.lin_agg(torch.cat(aggs, dim=-1))
        return self.act(self.norm(out)), idx, valid


def forward_centrality(idx: Tensor, valid: Tensor, z: Tensor, k: int) -> Tensor:
    """log(1 + #{downstream hits that have this hit among their k neighbours} / k).

    Same quantity as the old ``forward_local_centrality`` on the z-forward DAG,
    without its dependence on the arbitrary hit ordering.
    """
    B, N, K = idx.shape
    z_nbr = gather_neighbors(z.unsqueeze(-1), idx).squeeze(-1)
    upstream = (valid & (z_nbr < z.unsqueeze(-1))).float()
    counts = torch.zeros(B, N, device=idx.device).scatter_add_(1, idx.reshape(B, -1), upstream.reshape(B, -1))
    return torch.log1p(counts / k)


class GravNetClassifier(nn.Module):
    def __init__(self, dims, hidden: int = 64, space_dim: int = 4, prop_dim: int = 32, k: int = 16,
                 n_layers: int = 2, directional: bool = True, centrality: bool = True,
                 pooling: str = "attention", pool_heads: int = 4, pool_seeds: int = 5,
                 head_hidden: int = 64, head_layers: int = 2, dropout: float = 0.3,
                 use_event_features: bool = False):
        super().__init__()
        if pooling not in {"mean", "attention"}:
            raise ValueError(f"pooling must be 'mean' or 'attention', got {pooling!r}")
        self.k = k
        self.centrality = centrality
        self.use_event_features = use_event_features
        self.encoder = HitEncoder(dims.cont_dim, dims.cat_sizes, hidden)
        self.layers = nn.ModuleList(
            GravNetLayer(hidden, hidden, space_dim, prop_dim, k, directional) for _ in range(n_layers))
        self.pre_pool = nn.Linear(hidden + int(centrality), hidden)
        self.pool = AttentionPool(hidden, pool_heads, pool_seeds) if pooling == "attention" else None
        self.head = ClassifierHead(hidden, dims.n_classes, head_hidden, head_layers, dropout,
                                   event_dim=dims.event_dim if use_event_features else 0)

    @property
    def inputs(self):
        return ("points", "event") if self.use_event_features else ("points",)

    def forward(self, batch) -> Tensor:
        mask = batch["mask"]
        z = batch["cat"][..., STATION].float()
        h = self.encoder(batch["cont"], batch["cat"])
        idx = valid = None
        for layer in self.layers:
            h, idx, valid = layer(h, z, mask)
        if self.centrality:
            fc = forward_centrality(idx, valid, z, self.k).unsqueeze(-1).to(h.dtype)
            h = torch.cat([h, fc], dim=-1)
        h = self.pre_pool(h)
        pooled = self.pool(h, mask) if self.pool is not None else masked_mean(h, mask, 1)
        return self.head(pooled, batch.get("event"))

