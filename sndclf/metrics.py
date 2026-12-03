"""Classification metrics, saved predictions and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402


def confusion_matrix(labels: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    return np.bincount(labels * n_classes + pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def compute_metrics(probs: np.ndarray, labels: np.ndarray, class_names: Sequence[str]) -> Dict:
    """Accuracy, balanced accuracy (= mean per-class recall), per-class scores, AUCs."""
    C = len(class_names)
    pred = probs.argmax(axis=1)
    cm = confusion_matrix(labels, pred, C)
    support = cm.sum(axis=1)
    recall = np.divide(np.diag(cm), support, out=np.zeros(C), where=support > 0)
    predicted = cm.sum(axis=0)
    precision = np.divide(np.diag(cm), predicted, out=np.zeros(C), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(C), where=(precision + recall) > 0)

    auc = np.full(C, np.nan)
    for c in range(C):
        positives = labels == c
        if 0 < positives.sum() < len(labels):
            auc[c] = roc_auc_score(positives, probs[:, c])

    present = support > 0
    return {
        "n_events": int(len(labels)),
        "accuracy": float((pred == labels).mean()) if len(labels) else 0.0,
        "balanced_accuracy": float(recall[present].mean()) if present.any() else 0.0,
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "macro_auc": float(np.nanmean(auc)) if np.isfinite(auc).any() else float("nan"),
        "log_loss": float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1)).mean()),
        "per_class": {
            name: {"recall": float(recall[c]), "precision": float(precision[c]), "f1": float(f1[c]),
                   "auc": float(auc[c]), "support": int(support[c])}
            for c, name in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
    }


def summary_line(m: Dict) -> str:
    recalls = " ".join(f"{k} {v['recall']:.3f}" for k, v in m["per_class"].items())
    return f"acc {m['accuracy']:.4f} bal {m['balanced_accuracy']:.4f} auc {m['macro_auc']:.4f} [{recalls}]"


def save_predictions(path: Path, probs: np.ndarray, labels: np.ndarray, indices: np.ndarray,
                     class_names: Sequence[str]) -> None:
    np.savez_compressed(path, probs=probs.astype(np.float32), labels=labels.astype(np.int64),
                        indices=indices.astype(np.int64), class_names=np.array(class_names))


def load_predictions(path: Path):
    with np.load(path) as f:
        return f["probs"], f["labels"], f["indices"], [str(c) for c in f["class_names"]]


def write_report(out_dir: Path, split: str, probs: np.ndarray, labels: np.ndarray, indices: np.ndarray,
                 class_names: Sequence[str]) -> Dict:
    """Save predictions, metrics and plots for one split; return the metrics."""
    from sndclf.utils import save_json

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(probs, labels, class_names)
    save_predictions(out_dir / f"predictions_{split}.npz", probs, labels, indices, class_names)
    save_json(metrics, out_dir / f"metrics_{split}.json")
    plot_confusion(metrics["confusion_matrix"], class_names, out_dir / f"confusion_{split}.png",
                   title=f"{split}: balanced accuracy {metrics['balanced_accuracy']:.3f}")
    plot_roc(probs, labels, class_names, out_dir / f"roc_{split}.png")
    return metrics


# --------------------------------------------------------------------------- plots
def plot_confusion(cm, class_names: Sequence[str], path: Path, title: str = "") -> None:
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    C = len(class_names)
    fig, ax = plt.subplots(figsize=(1.3 * C + 2, 1.2 * C + 1.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(C))
    ax.set_xticklabels(class_names)
    ax.set_yticks(range(C))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(C):
        for j in range(C):
            ax.text(j, i, f"{norm[i, j]:.3f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title or "Confusion matrix (row-normalised)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(probs: np.ndarray, labels: np.ndarray, class_names: Sequence[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for c, name in enumerate(class_names):
        positives = labels == c
        if 0 < positives.sum() < len(labels):
            fpr, tpr, _ = roc_curve(positives, probs[:, c])
            ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC {roc_auc_score(positives, probs[:, c]):.3f})")
    ax.plot([0, 1], [0, 1], "--", lw=1, color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("One-vs-rest ROC")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history: List[Dict], path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_log_loss"] for h in history], label="val")
    axes[0].set_ylabel("Loss")
    axes[1].plot(epochs, [h["train_accuracy"] for h in history], label="train accuracy")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="val accuracy")
    axes[1].plot(epochs, [h["val_balanced_accuracy"] for h in history], label="val balanced accuracy")
    axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
