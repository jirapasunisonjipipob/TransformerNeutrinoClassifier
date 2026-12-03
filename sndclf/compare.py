"""Compare trained runs on the same split and build simple ensembles.

    python -m sndclf.compare runs --out runs/comparison        # every run inside runs/
    python -m sndclf.compare runs/transformer runs/bdt          # or pick runs (wildcards are fine)

For every run with predictions_<split>.npz the table lists accuracy, balanced
accuracy (mean per-class recall), per-class recall and macro AUC. Two
ensembles (averaged probabilities) are added: all runs, and the top-k runs
ranked on the *validation* split, so the test split is never used for choosing.
"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sndclf.metrics import compute_metrics, load_predictions, plot_confusion  # noqa: E402


def load_aligned(runs: List[Path], split: str) -> Tuple[Dict[str, np.ndarray], np.ndarray, List[str]]:
    """Probabilities of every run on the events common to all runs, sorted by event index."""
    loaded = {}
    for run in runs:
        probs, labels, indices, names = load_predictions(run / f"predictions_{split}.npz")
        order = np.argsort(indices)
        loaded[run.name] = (probs[order], labels[order], indices[order], names)
    common = None
    for _, _, idx, _ in loaded.values():
        common = idx if common is None else np.intersect1d(common, idx)
    if any(len(idx) != len(common) for _, _, idx, _ in loaded.values()):
        print(f"Warning: runs cover different {split} events; comparing on the {len(common)} shared ones")
    probs, labels, class_names = {}, None, None
    for name, (p, y, idx, names) in loaded.items():
        keep = np.isin(idx, common)
        probs[name] = p[keep]
        if labels is None:
            labels, class_names = y[keep], names
        elif names != class_names or not np.array_equal(labels, y[keep]):
            raise ValueError(f"Run {name} has different labels/classes; was it trained on another dataset?")
    return probs, labels, class_names


def table_rows(results: Dict[str, Dict], class_names: List[str]) -> List[Dict]:
    rows = []
    for name, m in results.items():
        row = {"model": name, "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"]}
        row.update({f"recall_{c}": m["per_class"][c]["recall"] for c in class_names})
        row.update({"macro_auc": m["macro_auc"], "log_loss": m["log_loss"]})
        rows.append(row)
    return sorted(rows, key=lambda r: -r["balanced_accuracy"])


def markdown_table(rows: List[Dict]) -> str:
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        lines.append("| " + " | ".join(r[k] if isinstance(r[k], str) else f"{r[k]:.4f}" for k in keys) + " |")
    return "\n".join(lines)


def plot_recalls(rows: List[Dict], class_names: List[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(rows) + 3), 4.5))
    width = 0.8 / (len(class_names) + 1)
    x = np.arange(len(rows))
    for i, c in enumerate(class_names):
        ax.bar(x + i * width, [r[f"recall_{c}"] for r in rows], width, label=c)
    ax.bar(x + len(class_names) * width, [r["balanced_accuracy"] for r in rows], width, label="balanced",
           color="black")
    ax.set_xticks(x + 0.4 - width / 2)
    ax.set_xticklabels([r["model"] for r in rows], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall (per-class accuracy)")
    ax.legend(ncol=len(class_names) + 1, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare(run_dirs: List[Path], out_dir: Path, split: str = "test", top_k: int = 3) -> List[Dict]:
    runs = [r for r in run_dirs if (r / f"predictions_{split}.npz").exists()]
    skipped = sorted(set(run_dirs) - set(runs))
    if skipped:
        print("Skipping (no predictions): " + ", ".join(str(s) for s in skipped))
    if not runs:
        raise SystemExit(f"No runs with predictions_{split}.npz found")

    probs, labels, class_names = load_aligned(runs, split)
    results = {name: compute_metrics(p, labels, class_names) for name, p in probs.items()}

    if len(runs) >= 2:
        results["ensemble_all"] = compute_metrics(np.mean(list(probs.values()), axis=0), labels, class_names)
        with_val = [r for r in runs if (r / "predictions_val.npz").exists()]
        if len(with_val) > top_k:
            val_probs, val_labels, _ = load_aligned(with_val, "val")
            val_score = {n: compute_metrics(p, val_labels, class_names)["balanced_accuracy"]
                         for n, p in val_probs.items()}
            chosen = sorted(val_score, key=val_score.get, reverse=True)[:top_k]
            name = f"ensemble_top{top_k}_val"
            results[name] = compute_metrics(np.mean([probs[n] for n in chosen], axis=0), labels, class_names)
            print(f"{name}: {', '.join(chosen)}")

    rows = table_rows(results, class_names)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"comparison_{split}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md = markdown_table(rows)
    (out_dir / f"comparison_{split}.md").write_text(
        f"# Model comparison ({split} split, {len(labels)} events)\n\n"
        "balanced_accuracy = mean of the per-class recalls.\n\n" + md + "\n", encoding="utf-8")
    plot_recalls(rows, class_names, out_dir / f"comparison_{split}.png")
    best = rows[0]["model"]
    plot_confusion(results[best]["confusion_matrix"], class_names, out_dir / f"confusion_best_{split}.png",
                   title=f"{best}: balanced accuracy {results[best]['balanced_accuracy']:.3f}")
    print(md)
    print(f"\nWritten to {out_dir}")
    return rows


def main(argv=None) -> List[Dict]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="Run directories")
    parser.add_argument("--out", default="runs/comparison")
    parser.add_argument("--split", default="test")
    parser.add_argument("--top-k", type=int, default=3, help="Size of the validation-selected ensemble")
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    return compare(expand_runs(args.runs, args.split, out), Path(args.out), args.split, args.top_k)


def expand_runs(patterns: List[str], split: str, exclude: Path) -> List[Path]:
    """Accept run folders, wildcards (expanded here, so it also works on Windows) or a parent folder."""
    found = []
    for pattern in patterns:
        for path in map(Path, sorted(glob.glob(pattern)) or [pattern]):
            if not path.is_dir() or path.resolve() == exclude:
                continue
            if (path / f"predictions_{split}.npz").exists():
                found.append(path)
            else:  # a parent folder such as runs/
                found += [c for c in sorted(path.iterdir()) if c.is_dir() and c.resolve() != exclude
                          and (c / f"predictions_{split}.npz").exists()]
    return list(dict.fromkeys(found))


if __name__ == "__main__":
    main()
