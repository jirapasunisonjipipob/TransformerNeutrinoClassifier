"""Gradient-boosted trees on the event-level summary features."""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from torch.utils.data import ConcatDataset, DataLoader

from sndclf.data.dataset import SNDDataset, collate
from sndclf.data.features import FeatureBuilder
from sndclf.data.store import EventStore
from sndclf.metrics import write_report
from sndclf.utils import class_weight_vector

BDT_PARAMS = ("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization",
              "n_iter_no_change")


def event_matrices(store: EventStore, builder: FeatureBuilder, splits: Sequence[str], num_workers: int,
                   max_events=None, label_map=None) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Event-feature matrix X, labels y and event indices for each split (one DataLoader pass)."""
    parts = [SNDDataset(store, s, builder, inputs=("event",), max_events=max_events, label_map=label_map)
             for s in splits]
    loader = DataLoader(ConcatDataset(parts), batch_size=512, shuffle=False, num_workers=num_workers,
                        collate_fn=collate)
    X, y, idx = [], [], []
    for batch in loader:
        X.append(batch["event"].numpy())
        y.append(batch["y"].numpy())
        idx.append(batch["index"].numpy())
    X, y, idx = np.concatenate(X), np.concatenate(y), np.concatenate(idx)
    bounds = np.cumsum([0] + [len(p) for p in parts])
    return {s: (X[a:b], y[a:b], idx[a:b]) for s, a, b in zip(splits, bounds[:-1], bounds[1:])}


def train_bdt(cfg: dict, args, store: EventStore, builder: FeatureBuilder, out_dir: Path, logger) -> Dict:
    tcfg = cfg["training"]
    workers = int(tcfg.get("num_workers", 4))
    class_names = store.class_names
    t0 = time.time()
    data = event_matrices(store, builder, ("train", "val", "test"), workers, args.max_events)
    logger.info(f"Event features: {data['train'][0].shape[1]} per event, built in {time.time() - t0:.0f}s")

    params = {k: cfg["model"][k] for k in BDT_PARAMS if k in cfg["model"]}
    clf = HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1,
                                         random_state=int(tcfg["seed"]), **params)
    X, y, _ = data["train"]
    weights = class_weight_vector(y, len(class_names), tcfg.get("class_weights", "inverse"))
    t0 = time.time()
    clf.fit(X, y, sample_weight=None if weights is None else weights[y])
    logger.info(f"BDT trained: {clf.n_iter_} iterations in {time.time() - t0:.0f}s")
    with open(out_dir / "bdt.pkl", "wb") as f:
        pickle.dump({"model": clf, "config": cfg, "feature_meta": builder.meta}, f)

    results = {"best_epoch": int(clf.n_iter_), "epochs_run": int(clf.n_iter_), "device": "cpu",
               "n_events": {split: int(len(data[split][1])) for split in data}}
    for split in ("val", "test"):
        X, y, idx = data[split]
        probs = np.zeros((len(y), len(class_names)), dtype=np.float32)
        probs[:, clf.classes_] = clf.predict_proba(X)  # robust if a class is absent from training
        results[split] = write_report(out_dir, split, probs, y, idx, class_names)
    return results
