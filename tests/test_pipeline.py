"""End-to-end smoke tests on tiny synthetic data (CPU, a few seconds per model)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from sndclf import compare, evaluate, train, train_all
from sndclf.data import prepare, synthetic
from sndclf.data.dataset import SNDDataset, collate
from sndclf.data.features import FeatureBuilder
from sndclf.data.prepare import stratified_split
from sndclf.data.store import EventStore

TINY = {
    "gravnet_base": [],
    "snd_gravnet": [],
    "dgcnn": ["model.dim=32", "model.n_layers=2"],
    "transformer": ["model.dim=32", "model.n_layers=1", "model.heads=4"],
    "hybrid": ["model.dim=32", "model.n_layers=1", "model.heads=4", "model.n_local=1"],
    "cnn": ["model.channels=[8,16]", "model.blocks_per_stage=1", "data.image.bins=32"],
    "bdt": ["model.max_iter=20"],
}


@pytest.fixture(autouse=True)
def reports_in_tmp(tmp_path, monkeypatch):
    """Keep test PDF reports out of the project's results/ folder."""
    monkeypatch.setattr(train, "REPO_ROOT", tmp_path)


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    raw = synthetic.main(["--out", str(root / "hits.pt"), "--events", "400", "--seed", "1"])
    return prepare.main(["--raw", str(raw), "--out", str(root / "data")])


def test_split_matches_old_pipeline():
    """Same algorithm as the old GNN_data_loader_oh_ori.py, so the same test events."""
    labels = np.random.default_rng(0).choice([0, 12, 14, 23], size=1000)
    split = stratified_split(labels, (0.5, 0.2, 0.3), seed=42)
    all_idx = np.concatenate(list(split.values()))
    assert len(all_idx) == len(np.unique(all_idx)) == len(labels)
    assert np.array_equal(split["test"], stratified_split(labels, (0.5, 0.2, 0.3), seed=42)["test"])
    for c in (0, 12, 14, 23):
        n = (labels == c).sum()
        assert (labels[split["train"]] == c).sum() == int(0.5 * n)


def test_prepare_finds_geometry(dataset_dir):
    store = EventStore(dataset_dir)
    assert store.class_names == ["bkg", "nueCC", "numuCC", "NC"]
    assert len(store.meta["planes"]) == len(synthetic.PLANES)
    assert store.meta["n_stations"] == 14
    assert sum(store.meta["split_counts"].values()) == len(store)


def test_features_are_finite_and_padding_invariant(dataset_dir):
    store = EventStore(dataset_dir)
    builder = FeatureBuilder(store.meta, {})
    ds = SNDDataset(store, "train", builder, inputs=("points", "event", "image"), max_hits=64)
    sample = ds[0]
    assert sample["event"].shape == (builder.event_dim,)
    assert sample["image"].shape == builder.image_shape
    assert len(sample["cont"]) <= 64
    for key in ("cont", "event", "image"):
        assert np.isfinite(sample[key]).all()
    batch = collate([ds[i] for i in range(4)])
    assert batch["cont"].shape[1] % 64 == 0 and batch["mask"].sum(1).min() > 0


@pytest.mark.parametrize("model", list(TINY))
def test_train_evaluate(model, dataset_dir, tmp_path):
    out = tmp_path / model
    sets = [f"--set={s}" for s in TINY[model]]
    results = train.main(["--data", str(dataset_dir), "--model", model, "--out", str(out), "--epochs", "1",
                          "--batch-size", "16", "--num-workers", "0", "--device", "cpu", *sets])
    assert 0.0 <= results["test"]["balanced_accuracy"] <= 1.0
    assert (out / "predictions_test.npz").exists() and (out / "report.pdf").exists()
    metrics = evaluate.main(["--run", str(out), "--num-workers", "0", "--device", "cpu"])
    assert metrics["accuracy"] == pytest.approx(results["test"]["accuracy"])


def test_compare_with_ensembles(dataset_dir, tmp_path):
    runs = []
    for model in ("bdt", "gravnet_base", "cnn", "snd_gravnet"):
        out = tmp_path / model
        sets = [f"--set={s}" for s in TINY[model]]
        train.main(["--data", str(dataset_dir), "--model", model, "--out", str(out), "--epochs", "1",
                    "--num-workers", "0", "--device", "cpu", *sets])
        runs.append(str(out))
    rows = compare.main([*runs, "--out", str(tmp_path / "cmp"), "--top-k", "2"])
    names = {r["model"] for r in rows}
    assert {"ensemble_all", "ensemble_top2_val"} <= names
    assert (tmp_path / "cmp" / "comparison_test.md").exists()


def test_train_all_then_move_project(dataset_dir, tmp_path, monkeypatch):
    """Relative paths only, spaces in folder names, and runs still work after the folder moves."""
    project = tmp_path / "project one"
    shutil.copytree(dataset_dir, project / "data" / "toy")
    monkeypatch.chdir(project)
    failed = train_all.main(["--data", "data/toy", "--models", "bdt", "gravnet_base", "--epochs", "1",
                             "--num-workers", "0", "--device", "cpu", "--max-events", "200"])
    assert failed == [] and Path("runs/comparison/comparison_test.md").exists()

    moved = tmp_path / "moved elsewhere"
    shutil.move(str(project), str(moved))
    monkeypatch.chdir(moved)
    for run in ("runs/bdt", "runs/gravnet_base"):
        assert evaluate.main(["--run", run, "--num-workers", "0", "--device", "cpu"])["n_events"] > 0
    assert len(compare.main(["runs", "--out", "runs/comparison"])) == 3  # 2 runs + ensemble_all


@pytest.mark.parametrize("how", ["ctrl_c", "pause_file"])
def test_pause_and_resume(how, dataset_dir, tmp_path, monkeypatch):
    """Ctrl+C or a PAUSE file mid-epoch saves progress; --resume finishes without repeating or skipping batches."""
    import csv

    from sndclf.data import dataset as dataset_module

    yielded = []
    original_iter = dataset_module.BucketBatchSampler.__iter__

    def counting_iter(self):
        for b in original_iter(self):
            if self.shuffle:  # training batches only
                yielded.append(b)
            yield b

    monkeypatch.setattr(dataset_module.BucketBatchSampler, "__iter__", counting_iter)
    original_to_device, calls = train.to_device, {"n": 0}

    out = tmp_path / "paused"

    def pause_at_call_30(batch, device):
        calls["n"] += 1
        if calls["n"] == 30:  # 2nd epoch, during training
            if how == "ctrl_c":
                raise KeyboardInterrupt
            (out / train.PAUSE_FILE).touch()  # what scripts/mac_run.sh pause does
        return original_to_device(batch, device)

    monkeypatch.setattr(train, "to_device", pause_at_call_30)
    with pytest.raises(SystemExit):
        train.main(["--data", str(dataset_dir), "--model", "gravnet_base", "--out", str(out), "--epochs", "3",
                    "--batch-size", "16", "--num-workers", "0", "--device", "cpu"])
    assert (out / "resume.pt").exists() and not (out / "results.json").exists()
    assert not (out / train.PAUSE_FILE).exists()

    monkeypatch.setattr(train, "to_device", original_to_device)
    results = train.main(["--resume", str(out), "--num-workers", "0", "--device", "cpu"])
    with open(out / "history.csv", encoding="utf-8") as f:
        assert [int(float(r["epoch"])) for r in csv.DictReader(f)] == [1, 2, 3]
    assert results["epochs_run"] == 3 and (out / "report.pdf").exists() and not (out / "resume.pt").exists()

    store = EventStore(dataset_dir)
    sizes = SNDDataset(store, "train", FeatureBuilder(store.meta, {}), max_hits=1024).sizes()
    per_epoch = len(dataset_module.BucketBatchSampler(sizes, 16, shuffle=True))
    # Ctrl+C lands before the batch is trained, so that one batch is fetched twice; a PAUSE file stops after it
    assert len(yielded) == 3 * per_epoch + (1 if how == "ctrl_c" else 0)
    with pytest.raises(SystemExit):  # a finished run has nothing to resume
        train.main(["--resume", str(out)])


def test_core_selection_keeps_dense_core_and_muon_hits():
    from sndclf.data.features import select_core_hits

    rng = np.random.default_rng(0)
    core = np.column_stack([rng.normal(0, 0.2, 100), np.full(100, 300.0), np.ones(100),
                            np.full(100, 4), np.ones(100), np.zeros(100)])        # dense SciFi core
    halo = np.column_stack([rng.uniform(-30, 30, 300), np.full(300, 300.0), np.ones(300),
                            np.full(300, 4), np.ones(300), np.zeros(300)])        # sparse SciFi halo
    muon = np.array([[5.0, 500.0, 1.0, 3, 1, 0.0]] * 5)                          # DS hits
    hits = np.vstack([core, halo, muon]).astype(np.float32)
    plane = (hits[:, 1] > 400).astype(np.int64)
    keep = select_core_hits(hits, plane, n_keep=120, rng=rng, window=1.0, halo_frac=0.25)
    assert len(keep) == 120 and np.all(np.diff(keep) > 0)
    assert set(range(400, 405)) <= set(keep)                                      # muon hits kept
    assert np.isin(np.arange(100), keep).mean() > 0.8                             # core mostly kept
    assert np.isin(np.arange(100, 400), keep).sum() >= 20                         # some halo kept


def test_gravnet_centrality_counts_upstream_neighbours():
    from sndclf.models.gravnet import forward_centrality

    # 3 hits in stations 0, 1, 2; every hit has the other two as neighbours.
    idx = torch.tensor([[[1, 2], [0, 2], [0, 1]]])
    valid = torch.ones(1, 3, 2, dtype=torch.bool)
    z = torch.tensor([[0.0, 1.0, 2.0]])
    fc = torch.expm1(forward_centrality(idx, valid, z, k=2)) * 2
    assert torch.allclose(fc, torch.tensor([[2.0, 1.0, 0.0]]))
