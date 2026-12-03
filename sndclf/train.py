"""Train one classifier on a prepared dataset.

    python -m sndclf.train --data data/snd_300cut --model transformer
    python -m sndclf.train --data data/snd_300cut --model dgcnn --epochs 80 --set model.k=24

``--model`` is a file name from configs/models/ (gravnet_base, snd_gravnet, dgcnn,
transformer, hybrid, cnn, bdt) or a path to your own YAML. The run directory
(default runs/<model>) receives the best checkpoint, the resolved config, the
training history, metrics_{val,test}.json, predictions_{val,test}.npz and plots.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import math
import os
import shutil
import signal
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch
import yaml
from torch import nn

from sndclf.checkpoint import save_checkpoint
from sndclf.config import REPO_ROOT, load_config, save_config
from sndclf.data.dataset import SNDDataset, make_loader
from sndclf.data.features import FeatureBuilder
from sndclf.data.store import EventStore
from sndclf.metrics import compute_metrics, plot_history, summary_line, write_report
from sndclf.models import InputDims, build_model, set_event_norm
from sndclf.utils import (class_weight_vector, count_parameters, find_run_data, free_disk_gb, get_device,
                          gpu_memory_gb, memory_pressure_critical, save_json, set_seed, setup_logging)

LOWER_IS_BETTER = {"log_loss"}


# --------------------------------------------------------------------------- helpers
class ModelEMA:
    """Exponential moving average of the weights; evaluated instead of the raw model."""

    def __init__(self, model: nn.Module, decay: float):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))  # short warm-up
        current = model.state_dict()
        for key, value in self.module.state_dict().items():
            if value.dtype.is_floating_point:
                value.mul_(d).add_(current[key].detach(), alpha=1 - d)
            else:
                value.copy_(current[key])


def amp_dtype(device: torch.device, enabled: bool) -> Optional[torch.dtype]:
    if not enabled or device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast(device: torch.device, dtype: Optional[torch.dtype]):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    # Asynchronous copies only from pinned memory on CUDA; on Apple MPS they can corrupt data.
    non_blocking = device.type == "cuda"
    return {k: v.to(device, non_blocking=non_blocking) for k, v in batch.items()}


def param_groups(model: nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        skip = p.ndim < 2 or "embs." in name or name.endswith(("cls", "seeds", "out_seed"))
        (no_decay if skip else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device, dtype: Optional[torch.dtype],
            stop: Optional[Callable[[], bool]] = None):
    model.eval()
    probs, labels, indices = [], [], []
    for batch in loader:
        if stop is not None and stop():
            raise KeyboardInterrupt
        batch = to_device(batch, device)
        with autocast(device, dtype):
            logits = model(batch)
        probs.append(torch.softmax(logits.float(), dim=-1).cpu())
        labels.append(batch["y"].cpu())
        indices.append(batch["index"].cpu())
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), torch.cat(indices).numpy()


def event_feature_stats(store: EventStore, builder: FeatureBuilder, split: str, max_events: int = 20000):
    ds = SNDDataset(store, split, builder, inputs=("event",), max_events=max_events)
    feats = np.stack([ds[i]["event"] for i in range(len(ds))]).astype(np.float64)
    return torch.tensor(feats.mean(0), dtype=torch.float32), torch.tensor(feats.std(0), dtype=torch.float32)


def hit_selection_args(data_cfg: dict) -> dict:
    return {"hit_selection": data_cfg.get("hit_selection", "random"),  # runs older than this option
            "core_window_cm": data_cfg.get("core_window_cm", 1.0),
            "halo_frac": data_cfg.get("halo_frac", 0.25)}


def is_better(value: float, best: Optional[float], metric: str) -> bool:
    if best is None or not math.isfinite(best):
        return math.isfinite(value)
    return value < best if metric in LOWER_IS_BETTER else value > best


RESUME_FILE = "resume.pt"
PAUSE_FILE = "PAUSE"  # create this file in a run folder to pause it (saved within one batch)


class SafetyGuard:
    """Pause (with progress saved) before the computer runs out of disk or memory and freezes."""

    def __init__(self, out_dir: Path, min_free_disk_gb: float, every_seconds: float = 20.0):
        self.out_dir, self.min_free = out_dir, float(min_free_disk_gb or 0)
        self.every, self.last = every_seconds, 0.0
        self.reason: Optional[str] = None

    def __call__(self) -> bool:
        if self.reason is None and time.time() - self.last >= self.every:
            self.last = time.time()
            free = free_disk_gb(self.out_dir)
            if free < self.min_free:
                self.reason = f"only {free:.1f} GB free on disk (free up space)"
            elif memory_pressure_critical():
                self.reason = "the computer is almost out of memory (close other apps)"
        return self.reason is not None


def save_resume(path: Path, model, ema, optimizer, scheduler, scaler, state: dict) -> None:
    """Everything needed to continue training exactly where it stopped (written atomically)."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(),
                "ema": ema.module.state_dict() if ema is not None else None,
                "ema_updates": ema.updates if ema is not None else 0,
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "state": state}, tmp)
    os.replace(tmp, path)


def load_resume(path: Path, model, ema, optimizer, scheduler, scaler, device) -> dict:
    saved = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    if ema is not None and saved["ema"] is not None:
        ema.module.load_state_dict(saved["ema"])
        ema.updates = saved["ema_updates"]
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    if scaler is not None and saved["scaler"] is not None:
        scaler.load_state_dict(saved["scaler"])
    return saved["state"]


# --------------------------------------------------------------------------- training
def train_network(cfg: dict, args, store: EventStore, builder: FeatureBuilder, out_dir: Path, logger,
                  resume: bool = False) -> Dict:
    tcfg, dcfg = cfg["training"], cfg["data"]
    device = get_device(args.device)
    fraction = float(tcfg.get("mps_memory_fraction") or 0)
    if device.type == "mps" and fraction > 0:  # out-of-memory error instead of swapping the whole Mac to a halt
        torch.mps.set_per_process_memory_fraction(fraction)
        logger.info(f"GPU memory capped at {fraction * torch.mps.recommended_max_memory() / 2**30:.1f} GB")
    class_names = store.class_names
    dims = InputDims(builder.cont_dim, builder.cat_sizes, builder.event_dim, builder.image_shape, len(class_names))
    model = build_model(cfg["model"], dims)
    inputs = model.inputs
    logger.info(f"Model {cfg['model']['name']} | {count_parameters(model):,} parameters | inputs {inputs} | device {device}")

    def dataset(split: str, train: bool) -> SNDDataset:
        return SNDDataset(store, split, builder, inputs=inputs, max_hits=dcfg.get("max_hits"), train=train,
                          hit_dropout=dcfg.get("hit_dropout", 0.0) if train else 0.0,
                          seed=tcfg["seed"], max_events=args.max_events, **hit_selection_args(dcfg))

    datasets = {"train": dataset("train", True), "val": dataset("val", False), "test": dataset("test", False)}
    workers = int(tcfg.get("num_workers", 4))
    loaders = {name: make_loader(ds, int(tcfg["batch_size"]), name == "train", workers, device, tcfg["seed"])
               for name, ds in datasets.items()}
    for name, ds in datasets.items():
        counts = np.bincount(ds.labels, minlength=len(class_names))
        logger.info(f"{name:5s}: {len(ds)} events  " + "  ".join(f"{c}={n}" for c, n in zip(class_names, counts)))

    if "event" in inputs:
        set_event_norm(model, *event_feature_stats(store, builder, "train"))
    model.to(device)

    weights = class_weight_vector(datasets["train"].labels, len(class_names), tcfg.get("class_weights", "inverse"))
    if weights is not None:
        logger.info("Class weights: " + "  ".join(f"{c}={w:.3f}" for c, w in zip(class_names, weights)))
        weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(tcfg.get("label_smoothing", 0.0)))

    epochs = int(tcfg["epochs"])
    optimizer = torch.optim.AdamW(param_groups(model, float(tcfg["weight_decay"])), lr=float(tcfg["lr"]))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=float(tcfg["lr"]), total_steps=max(epochs * len(loaders["train"]), 1),
        pct_start=float(tcfg.get("warmup_frac", 0.05)), anneal_strategy="cos", div_factor=25, final_div_factor=1e3)
    ema_decay = float(tcfg.get("ema_decay") or 0)
    ema = ModelEMA(model, ema_decay) if ema_decay > 0 else None
    dtype = amp_dtype(device, bool(tcfg.get("amp", True)))
    scaler = None
    if dtype == torch.float16:  # bf16 needs no loss scaling
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()
    grad_clip = float(tcfg.get("grad_clip") or 0)

    metric = tcfg.get("select_metric", "balanced_accuracy")
    patience = int(tcfg.get("early_stop_patience") or 0)
    feature_meta = builder.meta
    n_batches = len(loaders["train"])
    log_every = max(n_batches // 5, 1) if n_batches > 200 else 0
    save_every = float(tcfg.get("checkpoint_minutes", 15)) * 60
    resume_path = out_dir / RESUME_FILE
    pause_path = out_dir / PAUSE_FILE  # honoured even if created before training starts
    guard = SafetyGuard(out_dir, tcfg.get("min_free_disk_gb", 3))

    def pause_requested() -> bool:
        return pause_path.exists() or guard()

    def paused_message(where: str) -> str:
        why = f"Auto-paused to protect the computer: {guard.reason}." if guard.reason else f"Paused{where} and saved."
        return f"{why} Continue later with:  python -m sndclf.train --resume {out_dir}"

    if resume:
        state = load_resume(resume_path, model, ema, optimizer, scheduler, scaler, device)
        logger.info(f"Resuming: epoch {state['epoch']}, batch {state['step']}/{n_batches} "
                    f"({state['elapsed'] / 3600:.1f} h trained so far)")
    else:
        state = {"epoch": 1, "step": 0, "partial": [0.0, 0, 0], "best": None, "best_epoch": 0, "history": [],
                 "last_val": None, "done": False, "elapsed": 0.0}
        (out_dir / "best.pt").unlink(missing_ok=True)  # never pick up a checkpoint from an older run
        resume_path.unlink(missing_ok=True)

    session_start, last_save = time.time(), time.time()

    def snapshot() -> None:
        saved = dict(state, elapsed=state["elapsed"] + time.time() - session_start)
        save_resume(resume_path, model, ema, optimizer, scheduler, scaler, saved)

    try:
        while not state["done"] and state["epoch"] <= epochs:
            epoch, t0 = state["epoch"], time.time()
            sampler = loaders["train"].batch_sampler
            sampler.epoch, sampler.skip = epoch - 1, state["step"]  # same batch order; skip what is done
            model.train()
            for batch in loaders["train"]:
                batch = to_device(batch, device)
                with autocast(device, dtype):
                    logits = model(batch)
                loss = criterion(logits.float(), batch["y"])
                optimizer.zero_grad(set_to_none=True)
                if torch.isfinite(loss):
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                    else:
                        loss.backward()
                    if grad_clip > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    if ema is not None:
                        ema.update(model)
                    n = batch["y"].numel()
                    state["partial"][0] += loss.item() * n
                    state["partial"][1] += (logits.argmax(-1) == batch["y"]).sum().item()
                    state["partial"][2] += n
                else:
                    logger.info(f"  non-finite loss at batch {state['step'] + 1}, skipped")
                scheduler.step()
                state["step"] += 1
                if pause_requested():
                    raise KeyboardInterrupt
                if log_every and (state["step"] % log_every == 0 or state["step"] == 100):  # 100: early check
                    mem = gpu_memory_gb(device)
                    logger.info(f"  epoch {epoch} batch {state['step']}/{n_batches} "
                                f"loss {state['partial'][0] / max(state['partial'][2], 1):.4f}"
                                + (f" | GPU memory {mem:.1f} GB" if mem is not None else ""))
                if time.time() - last_save > save_every:
                    snapshot()
                    last_save = time.time()

            eval_model = ema.module if ema is not None else model
            probs, labels, _ = predict(eval_model, loaders["val"], device, dtype, stop=pause_requested)
            val = compute_metrics(probs, labels, class_names)
            loss_sum, correct, seen = state["partial"]
            row = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1), "train_accuracy": correct / max(seen, 1),
                   "val_log_loss": val["log_loss"], "val_accuracy": val["accuracy"],
                   "val_balanced_accuracy": val["balanced_accuracy"], "val_macro_auc": val["macro_auc"],
                   "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0,
                   **{f"val_recall_{c}": val["per_class"][c]["recall"] for c in class_names}}
            state["history"].append(row)
            state["last_val"] = val
            improved = is_better(val[metric], state["best"], metric)
            if improved:
                state["best"], state["best_epoch"] = val[metric], epoch
                save_checkpoint(out_dir / "best.pt", eval_model, cfg, dims, feature_meta, epoch, val)
            logger.info(f"epoch {epoch:3d}/{epochs} | train loss {row['train_loss']:.4f} "
                        f"acc {row['train_accuracy']:.4f} | val {summary_line(val)} | "
                        f"{row['seconds']:.0f}s{' *' if improved else ''}")
            state.update(epoch=epoch + 1, step=0, partial=[0.0, 0, 0])
            if patience and epoch - state["best_epoch"] >= patience:
                logger.info(f"Early stop: no {metric} improvement for {patience} epochs")
                state["done"] = True
            snapshot()
            last_save = time.time()
        state["done"] = True
        snapshot()
    except KeyboardInterrupt:
        snapshot()
        pause_path.unlink(missing_ok=True)
        logger.info(paused_message(""))
        raise SystemExit(130)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            snapshot()  # the failed batch had not changed the weights; keep everything done so far
        raise

    try:
        return finish_training(model, ema, cfg, dims, feature_meta, state, loaders, datasets, class_names,
                               out_dir, device, dtype, metric, session_start, pause_requested, logger)
    except KeyboardInterrupt:  # training itself is complete and saved; only the final evaluation reruns
        pause_path.unlink(missing_ok=True)
        logger.info(paused_message(" during the final evaluation"))
        raise SystemExit(130)


def finish_training(model, ema, cfg, dims, feature_meta, state, loaders, datasets, class_names, out_dir, device,
                    dtype, metric, session_start, pause_requested, logger) -> Dict:
    """Save last/best weights and history, then evaluate the best checkpoint on val and test."""
    history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
    last_epoch = history[-1]["epoch"]
    save_checkpoint(out_dir / "last.pt", ema.module if ema is not None else model, cfg, dims, feature_meta,
                    last_epoch, state["last_val"])
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, out_dir / "training_curves.png")

    if best is None:  # validation metric was never finite: fall back to the last weights
        (out_dir / "best.pt").write_bytes((out_dir / "last.pt").read_bytes())
        best_epoch, best = last_epoch, float("nan")
    logger.info(f"Best epoch {best_epoch} ({metric} {best:.4f}); evaluating best checkpoint")
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=False)["model_state"])
    results = {"best_epoch": best_epoch, "epochs_run": last_epoch, "n_parameters": count_parameters(model),
               "device": str(device), "n_events": {k: len(ds) for k, ds in datasets.items()},
               "train_seconds": state["elapsed"] + time.time() - session_start}
    for split in ("val", "test"):
        probs, labels, indices = predict(model, loaders[split], device, dtype, stop=pause_requested)
        results[split] = write_report(out_dir, split, probs, labels, indices, class_names)
    (out_dir / RESUME_FILE).unlink(missing_ok=True)  # finished: nothing left to resume
    return results


# --------------------------------------------------------------------------- entry point
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="Prepared dataset directory")
    parser.add_argument("--model", help="Model config name or YAML path")
    parser.add_argument("--resume", metavar="RUN_DIR",
                        help="Continue a paused run (Ctrl+C) with its saved settings; --device and "
                             "--num-workers may be changed")
    parser.add_argument("--out", help="Run directory (default: runs/<model>)")
    parser.add_argument("--base-config", help="Alternative base YAML (default: configs/base.yaml)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", default="auto", help="auto | cuda | cuda:1 | mps | cpu")
    parser.add_argument("--max-events", type=int, help="Use only the first N events of each split (quick tests)")
    parser.add_argument("--report-dir", help="Folder for the PDF report copy (default: results/ in the project)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="Override any config value, e.g. --set model.dim=192 (repeatable)")
    return parser


def main(argv=None) -> Dict:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume:
        out_dir = Path(args.resume)
        if not (out_dir / RESUME_FILE).exists():
            parser.error(f"nothing to resume in {out_dir} (no {RESUME_FILE}: finished, or never started)")
        cfg = yaml.safe_load((out_dir / "config.yaml").read_text(encoding="utf-8"))
        if args.num_workers is not None:
            cfg["training"]["num_workers"] = args.num_workers
        data = Path(args.data) if args.data else find_run_data(cfg["run"])
        if data is None:
            parser.error(f"cannot find the dataset of this run ({cfg['run'].get('data')}); pass --data")
        args.data, args.max_events = str(data), cfg["run"].get("max_events")
    else:
        if not (args.data and args.model):
            parser.error("--data and --model are required (or --resume RUN_DIR)")
        cli = {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "num_workers": args.num_workers}
        overrides = [f"training.{k}={v}" for k, v in cli.items() if v is not None] + args.overrides
        cfg = load_config(args.model, args.base_config, overrides)
        out_dir = Path(args.out or Path("runs") / Path(args.model).stem)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg["run"] = {"data": Path(args.data).as_posix(), "data_absolute": Path(args.data).resolve().as_posix(),
                      "model_config": args.model, "max_events": args.max_events}
        save_config(cfg, out_dir / "config.yaml")

    logger = setup_logging(out_dir / "train.log")
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)  # `kill` pauses like Ctrl+C
    set_seed(int(cfg["training"]["seed"]))
    store = EventStore(args.data)
    builder = FeatureBuilder(store.meta, cfg["data"])
    logger.info(f"{'Resuming' if args.resume else 'Run'} {out_dir} | data {args.data} | classes {store.class_names}")
    started = time.time()

    if cfg["model"]["name"] == "bdt":
        if args.resume:
            parser.error("BDT runs take minutes; just start them again")
        from sndclf.bdt import train_bdt
        results = train_bdt(cfg, args, store, builder, out_dir, logger)
    else:
        try:
            results = train_network(cfg, args, store, builder, out_dir, logger, resume=bool(args.resume))
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                logger.info("Out of GPU memory: lower --batch-size, or --set data.max_hits=512 "
                            f"(now batch_size={cfg['training']['batch_size']}, max_hits={cfg['data'].get('max_hits')})")
            raise

    results.setdefault("train_seconds", time.time() - started)
    results["finished"] = time.strftime("%Y-%m-%d %H:%M")
    save_json(results, out_dir / "results.json")
    for split in ("val", "test"):
        logger.info(f"{split:5s} {summary_line(results[split])}")
    save_pdf_report(out_dir, args.report_dir, logger)
    return results


def _raise_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt


def save_pdf_report(out_dir: Path, report_dir: Optional[str], logger) -> None:
    """<run>/report.pdf plus a dated copy in the results folder; never fails the run."""
    from sndclf.report import write_pdf_report

    try:
        pdf = write_pdf_report(out_dir)
        target = Path(report_dir) if report_dir else REPO_ROOT / "results"
        target.mkdir(parents=True, exist_ok=True)
        copy = target / f"{out_dir.name}_{time.strftime('%Y%m%d-%H%M')}.pdf"
        shutil.copyfile(pdf, copy)
        logger.info(f"PDF report: {copy}")
    except Exception as exc:  # the trained model and metrics are already saved
        logger.info(f"Could not write the PDF report ({exc}); retry with python -m sndclf.report --run {out_dir}")


if __name__ == "__main__":
    main()
