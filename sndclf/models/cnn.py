"""2D ResNet on detector images (one row per station, two channels per view)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from sndclf.models.layers import ClassifierHead


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride=(1, 1)):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout),
        )
        if cin == cout and tuple(stride) == (1, 1):
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.body(x) + self.skip(x))


class ImageCNN(nn.Module):
    def __init__(self, dims, channels=(32, 64, 128, 256), blocks_per_stage: int = 2, dropout: float = 0.2,
                 head_hidden: int = 256, head_layers: int = 2, use_event_features: bool = True):
        super().__init__()
        self.use_event_features = use_event_features
        cin = dims.image_shape[0]
        self.stem = nn.Sequential(nn.Conv2d(cin, channels[0], (3, 7), padding=(1, 3), bias=False),
                                  nn.BatchNorm2d(channels[0]), nn.ReLU(inplace=True))
        blocks, prev = [], channels[0]
        for i, c in enumerate(channels):
            for j in range(blocks_per_stage):
                # few stations along z, many pixels across: downsample the transverse axis only
                stride = (1, 2) if (i > 0 and j == 0) else (1, 1)
                blocks.append(ResBlock(prev, c, stride))
                prev = c
        self.blocks = nn.Sequential(*blocks)
        self.head = ClassifierHead(2 * prev, dims.n_classes, head_hidden, head_layers, dropout,
                                   event_dim=dims.event_dim if use_event_features else 0)

    @property
    def inputs(self):
        return ("image", "event") if self.use_event_features else ("image",)

    def forward(self, batch) -> Tensor:
        h = self.blocks(self.stem(batch["image"]))
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=-1)
        return self.head(pooled, batch.get("event"))
