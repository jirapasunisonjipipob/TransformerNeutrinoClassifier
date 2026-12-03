"""Evaluate a trained run on a split of any prepared dataset.

    python -m sndclf.evaluate --run runs/transformer                       # its own test split
    python -m sndclf.evaluate --run runs/transformer --data data/other --split test

Inputs are built with the plane table and normalisation stored in the run, so a
different dataset is scaled exactly like the training data.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import yaml

from sndclf.data.dataset import SNDDataset, make_loader
from sndclf.data.features import FeatureBuilder
from sndclf.data.store import EventStore
from sndclf.metrics import summary_line, write_report
from sndclf.utils import find_run_data, get_device


def label_map(train_classes, store: EventStore) -> np.ndarray:
    """Map the dataset's class indices onto the classes the model was trained on."""
    mapping = []
    for raw in store.meta["classes"]:
        if raw not in train_classes:
            raise ValueError(f"Dataset label {raw} was not a training class {train_classes}")
        mapping.append(train_classes.index(raw))
    return np.asarray(mapping, dtype=np.int64)


def training_data_path(run: Path) -> Path:
    info = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")).get("run", {})
    data = find_run_data(info)
    if data is None:
        raise FileNotFoundError(f"Cannot find the dataset {run.name} was trained on ({info.get('data')}); "
                                "pass it with --data")
    return data


def evaluate(run: Path, data: Path, split: str, out_dir: Path, device_name: str = "auto",
             batch_size: int = 128, num_workers: int = 4) -> Dict:
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    store = EventStore(data)

    if (run / "bdt.pkl").exists():
        from sndclf.bdt import event_matrices

        with open(run / "bdt.pkl", "rb") as f:
            saved = pickle.load(f)
        meta = saved["feature_meta"]
        builder = FeatureBuilder(meta, cfg["data"])
        X, y, idx = event_matrices(store, builder, [split], num_workers,
                                   label_map=label_map(meta["classes"], store))[split]
        clf = saved["model"]
        probs = np.zeros((len(y), len(meta["classes"])), dtype=np.float32)
        probs[:, clf.classes_] = clf.predict_proba(X)
    else:
        from sndclf.checkpoint import load_checkpoint
        from sndclf.train import amp_dtype, hit_selection_args, predict

        device = get_device(device_name)
        model, ckpt = load_checkpoint(run / "best.pt", device)
        meta = ckpt["feature_meta"]
        data_cfg = ckpt["config"]["data"]
        builder = FeatureBuilder(meta, data_cfg)
        ds = SNDDataset(store, split, builder, inputs=model.inputs, max_hits=data_cfg.get("max_hits"),
                        label_map=label_map(meta["classes"], store), **hit_selection_args(data_cfg))
        loader = make_loader(ds, batch_size, shuffle=False, num_workers=num_workers, device=device)
        probs, y, idx = predict(model, loader, device, amp_dtype(device, bool(ckpt["config"]["training"].get("amp"))))

    return write_report(out_dir, split, probs, y, idx, meta["class_names"])


def main(argv=None) -> Dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="Run directory written by sndclf.train")
    parser.add_argument("--data", help="Prepared dataset (default: the one used for training)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", help="Output directory (default: <run>/eval_<dataset>_<split>)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args(argv)

    run = Path(args.run)
    data = Path(args.data) if args.data else training_data_path(run)
    out = Path(args.out or run / f"eval_{data.name}_{args.split}")
    metrics = evaluate(run, data, args.split, out, args.device, args.batch_size, args.num_workers)
    print(f"{run.name} on {data.name}/{args.split}: {summary_line(metrics)}")
    print(f"Report written to {out}")
    return metrics


if __name__ == "__main__":
    main()
