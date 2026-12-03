"""YAML configuration: base defaults + model file + command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Iterable, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


def deep_merge(base: dict, override: Optional[dict]) -> dict:
    """Return a copy of ``base`` with ``override`` merged in recursively."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_model_config(name_or_path: str) -> Path:
    """Accept either a model name (``configs/models/<name>.yaml``) or a YAML path."""
    path = Path(name_or_path)
    if path.suffix in {".yaml", ".yml"} and path.exists():
        return path
    candidate = CONFIG_DIR / "models" / f"{name_or_path}.yaml"
    if candidate.exists():
        return candidate
    available = sorted(p.stem for p in (CONFIG_DIR / "models").glob("*.yaml"))
    raise FileNotFoundError(f"Unknown model config {name_or_path!r}. Available: {', '.join(available)}")


def _parse_value(raw: str):
    value = yaml.safe_load(raw)
    if isinstance(value, str):  # PyYAML reads "1e-3" as a string
        try:
            return float(value)
        except ValueError:
            pass
    return value


def apply_override(cfg: dict, item: str) -> None:
    """Apply one ``a.b.c=value`` override in place."""
    key, sep, raw = item.partition("=")
    if not sep or not key:
        raise ValueError(f"Override must look like key.sub=value, got {item!r}")
    node = cfg
    *parents, leaf = key.strip().split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = _parse_value(raw)


def load_config(model: str, base: Optional[str] = None, overrides: Iterable[str] = ()) -> dict:
    base_path = Path(base) if base else CONFIG_DIR / "base.yaml"
    cfg = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    cfg = deep_merge(cfg, yaml.safe_load(resolve_model_config(model).read_text(encoding="utf-8")))
    for item in overrides:
        apply_override(cfg, item)
    for section in ("data", "training", "model"):
        cfg.setdefault(section, {})
    if "name" not in cfg["model"]:
        raise ValueError("The model config must define model.name")
    return cfg


def save_config(cfg: dict, path: Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
