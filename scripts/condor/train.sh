#!/usr/bin/env bash
# HTCondor job: train one model on a GPU node.
# Arguments: DATA_DIR MODEL [extra sndclf.train arguments...]
# Environment (set by train.sub):
#   SNDCLF_REPO     repository path (the submit directory on AFS)
#   SNDCLF_ENV      optional: activate script of the Python environment (setup_lxplus.sh)
#   SNDCLF_OUT      optional: run directory (default: <DATA_DIR>_runs/<MODEL>)
#   SNDCLF_WORKERS  optional: data-loading worker processes (default 6)
set -euo pipefail
REPO=${SNDCLF_REPO:?set SNDCLF_REPO to the repository path}
if [[ -n "${SNDCLF_ENV:-}" ]]; then
  # shellcheck disable=SC1090
  source "$SNDCLF_ENV"
fi
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

DATA=${1%/}
MODEL=$2
shift 2
OUT=${SNDCLF_OUT:-${DATA}_runs/${MODEL}}

# Training reads events at random; doing that over the EOS mount is slow, so copy the
# dataset to the node's local disk first (about 1-3 minutes for 6.6 GB).
if [[ ! -f "$DATA/meta.json" ]]; then
  echo "ERROR: $DATA is not a prepared dataset (no meta.json)" >&2
  exit 1
fi
SCRATCH=${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}
LOCAL_DATA="$SCRATCH/$(basename "$DATA")"
echo "Copying $DATA -> $LOCAL_DATA"
rm -rf "$LOCAL_DATA"
cp -r "$DATA" "$LOCAL_DATA"

nvidia-smi --query-gpu=name,memory.total --format=csv || echo "nvidia-smi not available"
python3 -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

cd "$REPO"
python3 -m sndclf.train --data "$LOCAL_DATA" --model "$MODEL" --out "$OUT" \
  --num-workers "${SNDCLF_WORKERS:-6}" "$@"
echo "Results in $OUT"
