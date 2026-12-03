"""PyTorch dataset, padding collate function and size-bucketed batching."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from sndclf.data.features import FeatureBuilder, select_core_hits
from sndclf.data.store import EventStore


class SNDDataset(Dataset):
    """One split of a prepared dataset, producing the inputs a model asks for.

    ``inputs`` is any subset of ``("points", "event", "image")``. Point features
    are capped at ``max_hits`` hits per event. With ``hit_selection="core"`` the
    kept hits preserve the dense shower cores (see ``select_core_hits``); with
    ``"random"`` they are a uniform subset. The choice is fresh every epoch for
    training and fixed per event otherwise. Per-hit features, event features and
    images are always computed from every hit.
    """

    def __init__(self, store: EventStore, split: str, builder: FeatureBuilder, *,
                 inputs: Sequence[str] = ("points",), max_hits: Optional[int] = 1024,
                 train: bool = False, hit_dropout: float = 0.0, seed: int = 0,
                 max_events: Optional[int] = None, label_map: Optional[np.ndarray] = None,
                 hit_selection: str = "core", core_window_cm: float = 1.0, halo_frac: float = 0.25):
        if hit_selection not in {"core", "random"}:
            raise ValueError(f"hit_selection must be 'core' or 'random', got {hit_selection!r}")
        self.hit_selection = hit_selection
        self.core_window = float(core_window_cm)
        self.halo_frac = float(halo_frac)
        self.store = store
        self.builder = builder
        self.inputs = tuple(inputs)
        self.max_hits = int(max_hits) if max_hits else None
        self.train = train
        self.hit_dropout = float(hit_dropout)
        self.seed = seed
        indices = store.split_indices(split)
        self.indices = indices[:max_events] if max_events else indices
        labels = store.labels[self.indices]
        self.labels = label_map[labels] if label_map is not None else labels

    def __len__(self) -> int:
        return len(self.indices)

    def sizes(self) -> np.ndarray:
        n = self.store.n_hits[self.indices]
        return np.minimum(n, self.max_hits) if self.max_hits else n

    def _select_hits(self, hits: np.ndarray, plane: np.ndarray, index: int) -> Optional[np.ndarray]:
        n = len(hits)
        drop = self.train and self.hit_dropout > 0 and n > 8
        too_many = self.max_hits is not None and n > self.max_hits
        if not (drop or too_many):
            return None
        rng = np.random.default_rng() if self.train else np.random.default_rng(self.seed + index)
        keep = np.arange(n)
        if drop:
            kept = keep[rng.random(n) >= self.hit_dropout]
            keep = kept if len(kept) else keep
        if self.max_hits is not None and len(keep) > self.max_hits:
            if self.hit_selection == "core":
                keep = select_core_hits(hits, plane, self.max_hits, rng, self.core_window, self.halo_frac, keep)
            else:
                keep = np.sort(rng.choice(keep, self.max_hits, replace=False))
        return keep

    def __getitem__(self, i: int) -> Dict:
        index = int(self.indices[i])
        hits = self.store.event(index)
        sample = self.builder.encode(hits, points="points" in self.inputs,
                                     event="event" in self.inputs, image="image" in self.inputs)
        if "points" in self.inputs:
            keep = self._select_hits(hits, sample["cat"][:, 0], index)
            if keep is not None:
                sample["cont"], sample["cat"] = sample["cont"][keep], sample["cat"][keep]
        sample["y"] = int(self.labels[i])
        sample["index"] = index
        return sample


PAD_MULTIPLE = 64  # pad hit counts to a few fixed lengths so GPU kernels are reused across batches


def collate(samples: List[Dict]) -> Dict[str, torch.Tensor]:
    batch = {
        "y": torch.tensor([s["y"] for s in samples], dtype=torch.long),
        "index": torch.tensor([s["index"] for s in samples], dtype=torch.long),
    }
    first = samples[0]
    if "event" in first:
        batch["event"] = torch.from_numpy(np.stack([s["event"] for s in samples]))
    if "image" in first:
        batch["image"] = torch.from_numpy(np.stack([s["image"] for s in samples]))
    if "cont" in first:
        n_max = max(len(s["cont"]) for s in samples)
        n_max = -(-n_max // PAD_MULTIPLE) * PAD_MULTIPLE
        B = len(samples)
        cont = torch.zeros(B, n_max, first["cont"].shape[1])
        cat = torch.zeros(B, n_max, first["cat"].shape[1], dtype=torch.long)
        mask = torch.zeros(B, n_max, dtype=torch.bool)
        for b, s in enumerate(samples):
            n = len(s["cont"])
            cont[b, :n] = torch.from_numpy(s["cont"])
            cat[b, :n] = torch.from_numpy(s["cat"])
            mask[b, :n] = True
        batch.update(cont=cont, cat=cat, mask=mask)
    return batch


class BucketBatchSampler(Sampler):
    """Batches of events with similar hit counts, to keep padding small.

    Indices are shuffled, cut into chunks of ``batch_size * bucket_factor``,
    sorted by size inside each chunk, split into batches, and the batches are
    shuffled again.
    """

    def __init__(self, sizes: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0,
                 bucket_factor: int = 50):
        self.sizes = np.asarray(sizes)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.chunk = batch_size * bucket_factor
        self.epoch = 0  # selects the shuffle; set explicitly by the training loop
        self.skip = 0   # batches to skip at the start of the next pass (resuming mid-epoch)

    def _batches(self) -> List[np.ndarray]:
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(len(self.sizes)) if self.shuffle else np.arange(len(self.sizes))
        batches = []
        for start in range(0, len(order), self.chunk):
            part = order[start:start + self.chunk]
            part = part[np.argsort(self.sizes[part], kind="stable")]
            batches += [part[i:i + self.batch_size] for i in range(0, len(part), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterable[List[int]]:
        batches = self._batches()
        skip, self.skip = self.skip, 0
        self.epoch += 1
        for b in batches[skip:]:
            yield b.tolist()

    def __len__(self) -> int:
        n = len(self.sizes)
        full, rest = divmod(n, self.chunk)
        return full * math.ceil(self.chunk / self.batch_size) + math.ceil(rest / self.batch_size)


def make_loader(dataset: SNDDataset, batch_size: int, shuffle: bool, num_workers: int,
                device: torch.device, seed: int = 0) -> DataLoader:
    sampler = BucketBatchSampler(dataset.sizes(), batch_size, shuffle=shuffle, seed=seed)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
