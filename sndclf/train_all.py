"""Train several models on one dataset, then write the comparison table (works on any OS).

    python -m sndclf.train_all --data data/snd_300cut
    python -m sndclf.train_all --data data/snd_300cut --models bdt dgcnn hybrid --epochs 40 --set data.max_hits=2048

Every option not listed below (--epochs, --batch-size, --device, --max-events,
--set ...) is passed on unchanged to ``sndclf.train`` for each model. A model
that fails (e.g. out of memory) is reported and skipped; the others still run.
"""

from __future__ import annotations

import argparse
import gc
import traceback
from pathlib import Path
from typing import List

import torch

from sndclf import compare, train

DEFAULT_MODELS = ["bdt", "gravnet_base", "snd_gravnet", "dgcnn", "transformer", "hybrid", "cnn"]


def main(argv=None) -> List[str]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)  # never swallow train options like --max-events
    parser.add_argument("--data", required=True, help="Prepared dataset directory")
    parser.add_argument("--runs", default="runs", help="Parent directory for the run folders")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model configs to train")
    args, train_args = parser.parse_known_args(argv)

    runs, failed = Path(args.runs), []
    for model in args.models:
        print(f"\n=== {model} ===", flush=True)
        try:
            train.main(["--data", args.data, "--model", model, "--out", str(runs / model), *train_args])
        except Exception:  # keep going with the other models
            traceback.print_exc()
            failed.append(model)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    done = [str(runs / m) for m in args.models if (runs / m / "predictions_test.npz").exists()]
    if done:
        compare.main([*done, "--out", str(runs / "comparison")])
    if failed:
        print(f"\nFailed: {', '.join(failed)} (see the tracebacks above)")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
