"""Convert extracted SND@LHC hits into the compact dataset format used for training.

Accepted inputs (pass exactly one):

``--raw FILE``
    Hit file written by ``scripts/extract_hits_sndsw.py`` or by the old
    ``FCGNN/GNN_s_b.py``: a torch file with ``features`` (list of [n_hits, 6]
    tensors: xy, z, energy, det type, orientation, time) and ``flavours`` labels.
    On CERN EOS the one used by the old project is
    ``signal_background_data_new_dataset_with_time_300_cut/GNN_data_train_small_correct_all_flavour.pt``.
    The train/val/test split is recomputed exactly like the old
    ``GNN_data_loader_oh_ori.py`` (stratified 50/20/30, seed 42), so the test set
    is the one the old model was evaluated on.

``--legacy-dir DIR``
    Folder of PyG graphs written by the old ``GNN_data_loader_oh_ori.py``
    (``GNN_dataset_s_b_{train,val,test}.part*.pt`` + ``GNN_dataset_meta.pt``).
    The old split is kept. Needs ``torch_geometric`` installed (only for reading).

Example::

    python -m sndclf.data.prepare --raw GNN_data_train_small_correct_all_flavour.pt --out data/snd_300cut
"""

from __future__ import annotations

import argparse
import glob
import time
from collections import defaultdict
from math import floor
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
import torch

from sndclf.data.store import (COL_DET, COL_E, COL_ORI, COL_T, COL_XY, COL_Z, DEFAULT_CLASS_NAMES,
                               DET_NAMES, HIT_COLUMNS, HitWriter, valid_time, write_index)

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- loading
def _as_hit_array(event) -> np.ndarray:
    arr = event.numpy() if torch.is_tensor(event) else np.asarray(event)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, len(HIT_COLUMNS)), dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D hit array per event, got shape {arr.shape}")
    if arr.shape[1] == 6:
        return arr
    if arr.shape[1] == 7:  # variant with a QDC column: xy, z, energy, qdc, det, ori, time
        return arr[:, [0, 1, 2, 4, 5, 6]]
    raise ValueError(f"Unsupported number of hit columns: {arr.shape[1]} (expected 6 or 7)")


def iter_raw(path: Path, ratios: Sequence[float], seed: int) -> Iterator[Tuple[str, np.ndarray, int]]:
    """Yield (split, hits, label) from the per-event hit file (a pickle: only load files you trust).

    The split is drawn over all events before any filtering, exactly like the old pipeline.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    raw_events = payload["features"]
    labels = np.asarray(payload["flavours"], dtype=np.int64)
    if len(raw_events) != len(labels):
        raise ValueError(f"{len(raw_events)} events but {len(labels)} labels in {path}")
    for split, indices in stratified_split(labels, ratios, seed).items():
        for i in indices:
            hits = _as_hit_array(raw_events[i])
            raw_events[i] = None  # free the original copy as we go
            yield split, hits, int(labels[i])


def iter_legacy(directory: Path) -> Iterator[Tuple[str, np.ndarray, int]]:
    """Yield (split, hits, label) rebuilt from the old pre-processed PyG graphs, keeping their split."""
    try:
        import torch_geometric  # noqa: F401  (needed to unpickle Data objects)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Reading --legacy-dir needs torch_geometric: pip install torch_geometric") from exc

    meta = torch.load(directory / "GNN_dataset_meta.pt", map_location="cpu", weights_only=False)
    det_types = np.asarray(meta["det_types_known"], dtype=np.float32)
    n_ori = len(meta["ori_types_known"])
    det_cols = slice(3 + n_ori, 3 + n_ori + len(det_types))  # x = [xy, z, logE, ori one-hot, det one-hot]

    for split in SPLITS:
        parts = sorted(glob.glob(str(directory / f"GNN_dataset_s_b_{split}.part*.pt")))
        if not parts:
            raise FileNotFoundError(f"No GNN_dataset_s_b_{split}.part*.pt files in {directory}")
        for n, part in enumerate(parts, 1):
            for g in torch.load(part, map_location="cpu", weights_only=False):
                pos = g.pos.numpy().astype(np.float32)                 # raw xy, z, energy
                ori = g.flag.numpy().astype(np.float32)
                det = det_types[g.x[:, det_cols].argmax(dim=1).numpy()]
                t = g.z_time[:, 1].numpy().astype(np.float32)
                yield split, np.column_stack([pos[:, 0], pos[:, 1], pos[:, 2], det, ori, t]), int(g.y)
            if n % 20 == 0 or n == len(parts):
                print(f"  {split}: {n}/{len(parts)} files", flush=True)


# --------------------------------------------------------------------------- split
def stratified_split(labels: np.ndarray, ratios: Sequence[float] = (0.5, 0.2, 0.3),
                     seed: int = 42) -> Dict[str, np.ndarray]:
    """Stratified train/val/test split.

    Deliberately identical to the old ``GNN_data_loader_oh_ori.py`` (same RNG
    calls in the same order), so for the same input file and seed the test set
    is exactly the one used for the old model's results.
    """
    rng = np.random.default_rng(seed)
    by_class = defaultdict(list)
    for i, y in enumerate(labels):
        by_class[int(y)].append(i)

    train, val, test = [], [], []
    for idxs in by_class.values():
        idxs = np.array(idxs, dtype=np.int64)
        rng.shuffle(idxs)
        n_train = floor(ratios[0] * len(idxs))
        n_val = floor(ratios[1] * len(idxs))
        train.extend(idxs[:n_train])
        val.extend(idxs[n_train:n_train + n_val])
        test.extend(idxs[n_train + n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return {name: np.asarray(part, dtype=np.int64) for name, part in zip(SPLITS, (train, val, test))}


# --------------------------------------------------------------------------- geometry
def fit_planes(hits: np.ndarray, plane_tol: float = 2.0, station_tol: float = 5.0) -> List[dict]:
    """Find detector planes from the discrete hit z positions.

    Hits are grouped by (detector type, orientation); within a group, z values
    separated by more than ``plane_tol`` cm start a new plane. Planes of both
    orientations closer than ``station_tol`` cm are put in the same station.
    """
    det = hits[:, COL_DET].astype(np.int64)
    ori = hits[:, COL_ORI].astype(np.int64)
    z = hits[:, COL_Z].astype(np.float64)
    ok = np.isfinite(z) & (det >= 0) & (ori >= 0)
    key = det * 1000 + ori

    planes = []
    for k in np.unique(key[ok]):
        d, o = divmod(int(k), 1000)
        zs = np.unique(np.round(z[ok & (key == k)], 1))
        for group in np.split(zs, np.where(np.diff(zs) > plane_tol)[0] + 1):
            planes.append({"det": d, "ori": o, "z": float((group[0] + group[-1]) / 2),
                           "z_min": float(group[0]), "z_max": float(group[-1])})

    planes.sort(key=lambda p: (p["z"], p["det"], p["ori"]))
    station = 0
    for i, plane in enumerate(planes):
        if i > 0 and plane["z"] - planes[i - 1]["z"] > station_tol:
            station += 1
        plane["id"] = i
        plane["station"] = station
    return planes


# --------------------------------------------------------------------------- normalisation
def _mean_std(values: np.ndarray) -> Tuple[float, float]:
    values = values[np.isfinite(values)].astype(np.float64)
    if values.size < 2:
        return 0.0, 1.0
    return float(values.mean()), float(max(values.std(), 1e-6))


def fit_normalisation(hits: np.ndarray, offsets: np.ndarray, det_types: List[int],
                      ori_types: List[int]) -> dict:
    """Normalisation constants from a sample of training events (hits + their offsets)."""
    xy, z = hits[:, COL_XY], hits[:, COL_Z]
    loge = np.log1p(np.clip(np.nan_to_num(hits[:, COL_E], nan=0.0, posinf=0.0, neginf=0.0), 0, None))
    det, ori = hits[:, COL_DET].astype(np.int64), hits[:, COL_ORI].astype(np.int64)

    xy_stats = [_mean_std(xy[ori == o]) for o in ori_types] + [_mean_std(xy)]
    e_stats = [_mean_std(loge[det == d]) for d in det_types] + [_mean_std(loge)]

    rel_times = []
    for start, stop in zip(offsets[:-1], offsets[1:]):
        t = hits[start:stop, COL_T]
        t = t[valid_time(t)]
        if t.size > 1:
            rel_times.append(t - np.median(t))
    rel = np.concatenate(rel_times) if rel_times else np.zeros(1)
    mad = float(np.median(np.abs(rel - np.median(rel)))) * 1.4826
    time_scale = mad if mad > 1e-6 else max(float(rel.std()), 1.0)

    return {
        "xy_mean": [m for m, _ in xy_stats], "xy_std": [s for _, s in xy_stats],
        "z_mean": _mean_std(z)[0], "z_std": _mean_std(z)[1],
        "loge_mean": [m for m, _ in e_stats], "loge_std": [s for _, s in e_stats],
        "time_scale": time_scale,
    }


# --------------------------------------------------------------------------- main
def _sample_events(indices: np.ndarray, offsets: np.ndarray, hits: np.ndarray, max_events: int,
                   rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    chosen = np.sort(rng.choice(indices, size=min(max_events, len(indices)), replace=False))
    parts = [hits[offsets[i]:offsets[i + 1]] for i in chosen]
    lengths = np.array([len(p) for p in parts], dtype=np.int64)
    return np.concatenate(parts), np.concatenate([[0], np.cumsum(lengths)])


def _percentiles(values: np.ndarray) -> dict:
    if values.size == 0:
        return {}
    q = np.percentile(values, [1, 10, 50, 90, 99])
    return {"p1": float(q[0]), "p10": float(q[1]), "p50": float(q[2]), "p90": float(q[3]),
            "p99": float(q[4]), "max": int(values.max())}


def prepare(args: argparse.Namespace) -> Path:
    t0 = time.time()
    if args.raw:
        print(f"Loading raw hits from {args.raw}")
        events = iter_raw(Path(args.raw), args.ratios, args.seed)
        source = {"kind": "raw", "path": str(args.raw), "split_seed": args.seed, "ratios": list(args.ratios)}
    else:
        print(f"Loading legacy graphs from {args.legacy_dir}")
        events = iter_legacy(Path(args.legacy_dir))
        source = {"kind": "legacy", "path": str(args.legacy_dir)}

    writer = HitWriter(args.out)
    split_lists: Dict[str, List[int]] = {name: [] for name in SPLITS}
    raw_labels: List[int] = []
    n_seen = 0
    for split, hits, label in events:
        n_seen += 1
        if len(hits) >= args.min_hits:
            split_lists[split].append(writer.add(hits))
            raw_labels.append(abs(label))
    print(f"Kept {len(raw_labels)} / {n_seen} events with >= {args.min_hits} hits")
    if not raw_labels:
        raise RuntimeError("No events left after filtering")
    hits = writer.finalize()
    offsets = writer.offsets
    n_hits = np.diff(offsets)
    splits = {k: np.asarray(v, dtype=np.int64) for k, v in split_lists.items()}

    raw_labels = np.asarray(raw_labels, dtype=np.int64)
    classes = sorted(int(c) for c in np.unique(raw_labels))
    labels = np.searchsorted(classes, raw_labels)
    class_names = [DEFAULT_CLASS_NAMES.get(c, str(c)) for c in classes]

    rng = np.random.default_rng(args.seed)
    sample = np.asarray(hits[::max(1, len(hits) // 20_000_000)])  # strided: cheap on a memmap
    planes = fit_planes(sample, args.plane_tol, args.station_tol)
    det_types = sorted(int(d) for d in np.unique(sample[:, COL_DET].astype(np.int64)))
    ori_types = sorted(int(o) for o in np.unique(sample[:, COL_ORI].astype(np.int64)))

    train_hits, train_offsets = _sample_events(splits["train"], offsets, hits, 20_000, rng)
    norm = fit_normalisation(train_hits, train_offsets, det_types, ori_types)

    meta = {
        "source": source,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "columns": list(HIT_COLUMNS),
        "classes": classes,
        "class_names": class_names,
        "det_types": det_types,
        "ori_types": ori_types,
        "planes": planes,
        "n_stations": int(planes[-1]["station"] + 1) if planes else 0,
        "norm": norm,
        "n_events": int(len(labels)),
        "n_hits": int(len(hits)),
        "split_counts": {k: int(len(v)) for k, v in splits.items()},
        "class_counts": {k: np.bincount(labels[v], minlength=len(classes)).tolist() for k, v in splits.items()},
        "hits_per_event": {"all": _percentiles(n_hits),
                           **{name: _percentiles(n_hits[labels == i]) for i, name in enumerate(class_names)}},
    }
    out = write_index(args.out, offsets, labels, splits, meta)
    print_summary(meta)
    print(f"Wrote {out} in {time.time() - t0:.0f}s")
    return out


def print_summary(meta: dict) -> None:
    names = meta["class_names"]
    print("\nClasses:", ", ".join(f"{n} (label {c})" for n, c in zip(names, meta["classes"])))
    for split, counts in meta["class_counts"].items():
        print(f"  {split:5s}: " + "  ".join(f"{n}={c}" for n, c in zip(names, counts)))
    print("\nHits per event (p10 / p50 / p90 / p99 / max):")
    for key, q in meta["hits_per_event"].items():
        if q:
            print(f"  {key:8s} {q['p10']:7.0f} {q['p50']:7.0f} {q['p90']:7.0f} {q['p99']:7.0f} {q['max']:7d}")
    print(f"\nDetector planes found ({len(meta['planes'])}, {meta['n_stations']} stations):")
    for p in meta["planes"]:
        view = "vertical (x)" if p["ori"] == 1 else "horizontal (y)"
        print(f"  plane {p['id']:2d}  station {p['station']:2d}  {DET_NAMES.get(p['det'], p['det']):6s} "
              f"{view:15s} z = {p['z']:8.2f} cm  (spread {p['z_max'] - p['z_min']:.2f})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw", help="Raw hit file (.pt) with 'features' and 'flavours'")
    source.add_argument("--legacy-dir", help="Folder with the old GNN_dataset_s_b_*.part*.pt graphs")
    parser.add_argument("--out", required=True, help="Output dataset directory")
    parser.add_argument("--seed", type=int, default=42, help="Split seed (42 = same split as the old project)")
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.5, 0.2, 0.3), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--min-hits", type=int, default=1, help="Drop events with fewer hits")
    parser.add_argument("--plane-tol", type=float, default=2.0, help="z gap (cm) separating planes")
    parser.add_argument("--station-tol", type=float, default=5.0, help="z gap (cm) separating stations")
    return parser


def main(argv=None) -> Path:
    return prepare(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
