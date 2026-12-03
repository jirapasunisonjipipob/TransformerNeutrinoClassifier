"""Compact on-disk dataset format.

A prepared dataset is a directory with

    hits.npy     float32 [n_hits, 6]  raw hit columns (see HIT_COLUMNS), all events concatenated
    offsets.npy  int64   [n_events+1] event i owns hits[offsets[i]:offsets[i+1]]
    labels.npy   int64   [n_events]   class index into meta["classes"]
    split.npz    int64 arrays "train", "val", "test" with event indices
    meta.json    classes, detector vocabularies, plane table, normalisation constants

``hits.npy`` is memory-mapped, so datasets much larger than RAM can be used and
DataLoader workers share the page cache instead of copying the data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from sndclf.utils import load_json, save_json

HIT_COLUMNS = ("xy", "z", "energy", "det", "ori", "time")
COL_XY, COL_Z, COL_E, COL_DET, COL_ORI, COL_T = range(len(HIT_COLUMNS))

# Labels written by the extraction step.
DEFAULT_CLASS_NAMES = {0: "bkg", 12: "nueCC", 14: "numuCC", 16: "nutauCC", 23: "NC"}
DET_NAMES = {1: "veto", 2: "us", 3: "ds", 4: "scifi"}
SCIFI_DET = 4

# Hit times above this are corrupt in the SND MC (values up to 1e20 occur); treat them as missing.
MAX_VALID_TIME = 1.0e4


def valid_time(t: np.ndarray) -> np.ndarray:
    return np.isfinite(t) & (t >= 0) & (t <= MAX_VALID_TIME)


FORMAT_VERSION = 1


class EventStore:
    """Read-only access to a prepared dataset directory."""

    def __init__(self, root):
        self.root = Path(root)
        if not (self.root / "meta.json").exists():
            raise FileNotFoundError(
                f"{self.root} is not a prepared dataset (no meta.json). "
                "Create one with `python -m sndclf.data.prepare`."
            )
        self.meta = load_json(self.root / "meta.json")
        self.offsets = np.load(self.root / "offsets.npy")
        self.labels = np.load(self.root / "labels.npy")
        with np.load(self.root / "split.npz") as split:
            self.splits: Dict[str, np.ndarray] = {k: split[k] for k in split.files}
        self._hits = None

    # The memmap is reopened lazily in every DataLoader worker instead of being pickled.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_hits"] = None
        return state

    @property
    def hits(self) -> np.ndarray:
        if self._hits is None:
            self._hits = np.load(self.root / "hits.npy", mmap_mode="r")
        return self._hits

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def class_names(self):
        return list(self.meta["class_names"])

    @property
    def n_hits(self) -> np.ndarray:
        return np.diff(self.offsets)

    def split_indices(self, name: str) -> np.ndarray:
        if name not in self.splits:
            raise KeyError(f"Split {name!r} not found; available: {sorted(self.splits)}")
        return self.splits[name]

    def event(self, index: int) -> np.ndarray:
        start, stop = self.offsets[index], self.offsets[index + 1]
        return np.array(self.hits[start:stop], dtype=np.float32)


class HitWriter:
    """Append events to ``hits.npy`` without holding the whole dataset in memory.

    Hits are streamed to a temporary raw file; ``finalize`` turns it into a
    standard memory-mapped ``.npy`` (copied in chunks) and returns it.
    """

    CHUNK_ROWS = 4_000_000

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._tmp_path = self.root / "hits.tmp"
        self._tmp = open(self._tmp_path, "wb")
        self.lengths = []

    def add(self, hits: np.ndarray) -> int:
        """Append one event; returns its index in the store."""
        self._tmp.write(np.ascontiguousarray(hits, dtype=np.float32).tobytes())
        self.lengths.append(len(hits))
        return len(self.lengths) - 1

    def finalize(self) -> np.ndarray:
        self._tmp.close()
        n = int(sum(self.lengths))
        width = len(HIT_COLUMNS)
        out = np.lib.format.open_memmap(self.root / "hits.npy", mode="w+", dtype=np.float32, shape=(n, width))
        if n:
            src = np.memmap(self._tmp_path, dtype=np.float32, mode="r", shape=(n, width))
            for start in range(0, n, self.CHUNK_ROWS):
                out[start:start + self.CHUNK_ROWS] = src[start:start + self.CHUNK_ROWS]
            del src
        out.flush()
        self._tmp_path.unlink()
        return np.load(self.root / "hits.npy", mmap_mode="r")

    @property
    def offsets(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.lengths, dtype=np.int64)]).astype(np.int64)


def write_index(root, offsets: np.ndarray, labels: np.ndarray, splits: Dict[str, np.ndarray], meta: dict) -> Path:
    """Write everything except hits.npy (see HitWriter)."""
    root = Path(root)
    np.save(root / "offsets.npy", offsets.astype(np.int64))
    np.save(root / "labels.npy", labels.astype(np.int64))
    np.savez(root / "split.npz", **{k: np.asarray(v, dtype=np.int64) for k, v in splits.items()})
    save_json({"format_version": FORMAT_VERSION, **meta}, root / "meta.json")
    return root
