"""One PDF summarising a finished run: metrics, confusion matrices, ROC, training curves, config.

Written automatically at the end of ``sndclf.train``; regenerate any time with

    python -m sndclf.report --run runs/transformer
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from sndclf.metrics import load_predictions  # noqa: E402
from sndclf.utils import load_json  # noqa: E402

A4 = (8.27, 11.69)
# Old SNDShowerClassifier on the same test split (SNDShowerClassifier_Full_FC_RD_300cut, 150 epochs).
OLD_MODEL_RECALL = {"bkg": 0.988, "nueCC": 0.791, "numuCC": 0.912, "NC": 0.633}


def _read_history(run: Path) -> List[Dict[str, float]]:
    path = run / "history.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _shorten(text: str, width: int = 95) -> str:
    return text if len(text) <= width else "..." + text[-(width - 3):]


def _table(ax, rows: List[List[str]], header: List[str], title: str, highlight_col: Optional[int] = None) -> None:
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11, pad=4)
    table = ax.table(cellText=rows, colLabels=header, loc="upper left", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#eeeeee")
        if highlight_col is not None and c == highlight_col and r > 0:
            cell.set_text_props(fontweight="bold")


def _summary_page(pdf: PdfPages, run: Path, cfg: dict, results: dict) -> None:
    test, names = results["test"], list(results["test"]["per_class"])
    info = cfg.get("run", {})
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.95, f"SND@LHC classifier report: {run.name}", fontsize=16, weight="bold")
    seconds = results.get("train_seconds")
    counts = results.get("n_events", {})
    lines = [
        f"Model: {cfg['model']['name']} (config {info.get('model_config', '?')})"
        + (f", {results['n_parameters']:,} parameters" if results.get("n_parameters") else ""),
        f"Dataset: {_shorten(str(info.get('data', '?')))}",
        "Events: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()) if counts else "",
        (f"Boosting iterations: {results.get('best_epoch', '?')}" if cfg["model"]["name"] == "bdt"
         else f"Best epoch: {results.get('best_epoch', '?')} of {results.get('epochs_run', '?')}")
        + (f" | training time {seconds / 3600:.1f} h" if seconds else "")
        + (f" | device {results['device']}" if results.get("device") else ""),
        f"Report created: {results.get('finished', '')}",
    ]
    if info.get("max_events"):
        lines.append(f"NOTE: quick run on the first {info['max_events']:,} events of each split only.")
    for i, line in enumerate(l for l in lines if l):
        fig.text(0.07, 0.915 - i * 0.022, line, fontsize=9.5)

    headline = (f"Test: balanced accuracy {test['balanced_accuracy']:.3f}  |  accuracy {test['accuracy']:.3f}"
                f"  |  macro AUC {test['macro_auc']:.3f}")
    fig.text(0.07, 0.775, headline, fontsize=12, weight="bold")

    rows = [[n, f"{p['recall']:.3f}", f"{p['precision']:.3f}", f"{p['f1']:.3f}", f"{p['auc']:.3f}",
             f"{p['support']:,}"] for n, p in test["per_class"].items()]
    _table(fig.add_axes([0.07, 0.60, 0.86, 0.15]), rows,
           ["class", "recall (accuracy)", "precision", "F1", "AUC", "events"], "Test split, per class",
           highlight_col=1)

    val = results.get("val")
    if val:
        rows = [[split, f"{m['accuracy']:.3f}", f"{m['balanced_accuracy']:.3f}", f"{m['macro_auc']:.3f}",
                 f"{m['log_loss']:.3f}"] for split, m in (("val", val), ("test", test))]
        _table(fig.add_axes([0.07, 0.49, 0.86, 0.08]), rows,
               ["split", "accuracy", "balanced accuracy", "macro AUC", "log loss"], "Overall")

    if set(names) == set(OLD_MODEL_RECALL):
        old_bal = float(np.mean(list(OLD_MODEL_RECALL.values())))
        rows = [[n, f"{OLD_MODEL_RECALL[n]:.3f}", f"{test['per_class'][n]['recall']:.3f}",
                 f"{test['per_class'][n]['recall'] - OLD_MODEL_RECALL[n]:+.3f}"] for n in names]
        rows.append(["balanced", f"{old_bal:.3f}", f"{test['balanced_accuracy']:.3f}",
                     f"{test['balanced_accuracy'] - old_bal:+.3f}"])
        title = "Per-class accuracy vs the old SNDShowerClassifier (same test split)"
        if info.get("max_events"):
            title += " - only indicative for a quick run"
        _table(fig.add_axes([0.07, 0.27, 0.86, 0.17]), rows, ["class", "old model", "this run", "difference"],
               title, highlight_col=3)
    fig.text(0.07, 0.06, "Recall = fraction of true events of a class that are classified correctly. "
             "Balanced accuracy = mean recall over classes.", fontsize=8, color="#555555")
    pdf.savefig(fig)
    plt.close(fig)


def _confusion_page(pdf: PdfPages, results: dict) -> None:
    splits = [s for s in ("test", "val") if s in results]
    fig, axes = plt.subplots(len(splits), 1, figsize=A4)
    axes = np.atleast_1d(axes)
    for ax, split in zip(axes, splits):
        m = results[split]
        names = list(m["per_class"])
        cm = np.asarray(m["confusion_matrix"], dtype=float)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{norm[i, j]:.3f}\n({int(cm[i, j]):,})", ha="center", va="center", fontsize=9,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_title(f"Confusion matrix, {split} split (rows sum to 1)")
    fig.tight_layout(pad=2.5)
    pdf.savefig(fig)
    plt.close(fig)


def _roc_page(pdf: PdfPages, run: Path) -> None:
    path = run / "predictions_test.npz"
    if not path.exists():
        return
    probs, labels, _, names = load_predictions(path)
    fig, ax = plt.subplots(figsize=(A4[0], A4[0]))
    for c, name in enumerate(names):
        positives = labels == c
        if 0 < positives.sum() < len(labels):
            fpr, tpr, _ = roc_curve(positives, probs[:, c])
            ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC {roc_auc_score(positives, probs[:, c]):.3f})")
    ax.plot([0, 1], [0, 1], "--", lw=1, color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("One-vs-rest ROC curves, test split")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout(pad=2.0)
    pdf.savefig(fig)
    plt.close(fig)


def _history_page(pdf: PdfPages, history: List[Dict[str, float]]) -> None:
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    recall_keys = [k for k in history[0] if k.startswith("val_recall_")]
    fig, axes = plt.subplots(3 if recall_keys else 2, 1, figsize=A4)
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train loss")
    axes[0].plot(epochs, [h["val_log_loss"] for h in history], label="val log loss")
    axes[0].set_title("Loss")
    axes[1].plot(epochs, [h["train_accuracy"] for h in history], label="train accuracy")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="val accuracy")
    axes[1].plot(epochs, [h["val_balanced_accuracy"] for h in history], label="val balanced accuracy", lw=2)
    axes[1].set_title("Accuracy")
    if recall_keys:
        for k in recall_keys:
            axes[2].plot(epochs, [h[k] for h in history], label=k.replace("val_recall_", ""))
        axes[2].set_title("Validation accuracy per class")
        axes[2].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout(pad=2.0)
    pdf.savefig(fig)
    plt.close(fig)


def _config_page(pdf: PdfPages, cfg: dict) -> None:
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.95, "Configuration", fontsize=14, weight="bold")
    text = yaml.safe_dump(cfg, sort_keys=False)
    fig.text(0.07, 0.92, text, fontsize=7.5, family="monospace", va="top")
    pdf.savefig(fig)
    plt.close(fig)


def write_pdf_report(run: Path, pdf_path: Optional[Path] = None) -> Path:
    run = Path(run)
    pdf_path = Path(pdf_path or run / "report.pdf")
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    results = load_json(run / "results.json")
    with PdfPages(pdf_path) as pdf:
        _summary_page(pdf, run, cfg, results)
        _confusion_page(pdf, results)
        _roc_page(pdf, run)
        _history_page(pdf, _read_history(run))
        _config_page(pdf, cfg)
    return pdf_path


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="Finished run directory")
    parser.add_argument("--out", help="PDF path (default: <run>/report.pdf)")
    args = parser.parse_args(argv)
    path = write_pdf_report(Path(args.run), Path(args.out) if args.out else None)
    print(f"Report written to {path}")
    return path


if __name__ == "__main__":
    main()
