"""Model registry. Add a new architecture by registering its class in ``MODELS``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn

from sndclf.models.cnn import ImageCNN
from sndclf.models.dgcnn import DGCNNClassifier
from sndclf.models.gravnet import GravNetClassifier
from sndclf.models.layers import EventEncoder
from sndclf.models.transformer import HitTransformer

MODELS = {
    "gravnet": GravNetClassifier,
    "dgcnn": DGCNNClassifier,
    "transformer": HitTransformer,
    "cnn": ImageCNN,
}


@dataclass
class InputDims:
    cont_dim: int
    cat_sizes: Tuple[int, ...]
    event_dim: int
    image_shape: Tuple[int, int, int]
    n_classes: int


def build_model(model_cfg: dict, dims: InputDims) -> nn.Module:
    params = dict(model_cfg)
    name = params.pop("name")
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; available: {sorted(MODELS)} (and 'bdt')")
    return MODELS[name](dims, **params)


def set_event_norm(model: nn.Module, mean: torch.Tensor, std: torch.Tensor) -> None:
    for module in model.modules():
        if isinstance(module, EventEncoder):
            module.set_norm(mean, std)
