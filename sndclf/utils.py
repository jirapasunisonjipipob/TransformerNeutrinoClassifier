"""Small shared helpers: devices, seeding, logging, JSON."""

from __future__ import annotations

import json
import logging
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def free_disk_gb(path) -> float:
    return shutil.disk_usage(path).free / 2**30


def memory_pressure_critical() -> bool:
    """True when macOS reports critical memory pressure (the step before the system freezes)."""
    if sys.platform != "darwin":
        return False
    try:
        out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out.strip() or 1) >= 4  # 1 normal, 2 warning, 4 critical
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def gpu_memory_gb(device: torch.device) -> Optional[float]:
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if device.type == "cuda":
        return torch.cuda.max_memory_reserved(device) / 2**30
    return None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_logging(log_file: Optional[Path] = None, name: str = "sndclf") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def _to_jsonable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def save_json(obj, path: Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=_to_jsonable), encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def find_run_data(run_info: dict) -> Optional[Path]:
    """Dataset of a run: the path as typed (relative to the current folder), else the absolute one."""
    for key in ("data", "data_absolute"):
        if run_info.get(key) and (Path(run_info[key]) / "meta.json").exists():
            return Path(run_info[key])
    return None


def class_weight_vector(labels: np.ndarray, n_classes: int, mode: Optional[str]) -> Optional[np.ndarray]:
    """Per-class loss weights normalised so the average weight per event is 1.

    ``inverse`` (as in the old project) makes every class count equally,
    ``sqrt_inverse`` is a softer compromise, ``none`` disables weighting.
    """
    if mode in (None, "none"):
        return None
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    freq = counts / counts.sum()
    if mode == "inverse":
        w = 1.0 / np.maximum(freq, 1e-12)
    elif mode == "sqrt_inverse":
        w = 1.0 / np.sqrt(np.maximum(freq, 1e-12))
    else:
        raise ValueError(f"class_weights must be inverse, sqrt_inverse or none; got {mode!r}")
    return w / (w * freq).sum()


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
