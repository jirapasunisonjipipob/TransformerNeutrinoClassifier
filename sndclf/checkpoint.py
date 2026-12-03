"""Saving and restoring trained networks together with everything needed to use them."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Tuple

import torch
from torch import nn

from sndclf.models import InputDims, build_model


def save_checkpoint(path: Path, model: nn.Module, cfg: dict, dims: InputDims, feature_meta: dict,
                    epoch: int, val_metrics: dict) -> None:
    torch.save({
        "model_state": model.state_dict(),
        "config": cfg,
        "dims": asdict(dims),
        "feature_meta": feature_meta,
        "epoch": epoch,
        "val_metrics": val_metrics,
    }, path)


def load_checkpoint(path: Path, device: torch.device) -> Tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    dims = ckpt["dims"]
    dims["cat_sizes"] = tuple(dims["cat_sizes"])
    dims["image_shape"] = tuple(dims["image_shape"])
    model = build_model(ckpt["config"]["model"], InputDims(**dims))
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt
