#!/usr/bin/env bash
# Control the long training run on this Mac (Claude uses it; works by hand too).
#
#   scripts/mac_run.sh start    start in the background; an unfinished run of the same name is removed
#   scripts/mac_run.sh pause    save progress and stop (takes a few seconds)
#   scripts/mac_run.sh resume   continue a paused run
#   scripts/mac_run.sh status   running or not, and the latest progress lines
#
# Defaults: the 5-epoch full-data transformer run. Override with environment
# variables, e.g.  RUN=runs/other EPOCHS=10 scripts/mac_run.sh start
#
# Leaves room for macOS: low CPU priority, 3 data workers, GPU memory capped (training.mps_memory_fraction),
# and training auto-pauses (progress saved) if free disk or memory runs out.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${RUN:-runs/transformer_5ep}
DATA=${DATA:-data/snd_300cut}
MODEL=${MODEL:-transformer}
EPOCHS=${EPOCHS:-5}
EXTRA=${EXTRA:---set data.max_hits=512 --batch-size 16 --set model.grad_checkpoint=true}   # about 4-5 GB GPU memory
WORKERS=${WORKERS:-3}
MIN_FREE_GB=${MIN_FREE_GB:-5}   # refuse to start below this much free disk (macOS needs it for swap)
PY=${PY:-.venv/bin/python}

running() { pgrep -f "sndclf.train .*${RUN}( |$)" > /dev/null; }
# Low CPU priority and few CPU threads, so the desktop stays responsive
launch() { OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 nohup caffeinate -i nice -n 10 "$PY" -m sndclf.train "$@" \
             --num-workers "$WORKERS" >> "$RUN/console.log" 2>&1 & }
check_disk() {
  local free
  free=$(df -g . | awk 'NR==2 {print $4}')
  if (( free < MIN_FREE_GB )); then
    echo "Only ${free} GB free on disk; free at least ${MIN_FREE_GB} GB first (macOS needs it for swap)"; exit 1
  fi
  if (( free < 15 )); then echo "Note: only ${free} GB free on disk; 15+ GB is safer"; fi
}

case "${1:-status}" in
  start)
    if running; then echo "Already running: $RUN (pause it first)"; exit 1; fi
    check_disk
    if [[ -d "$RUN" && ! -f "$RUN/results.json" ]]; then
      echo "Removing unfinished run $RUN"
      rm -rf "$RUN"
    elif [[ -f "$RUN/results.json" ]]; then
      kept="${RUN}_$(date +%Y%m%d-%H%M)"
      mv "$RUN" "$kept"
      echo "Kept the finished run as $kept"
    fi
    mkdir -p "$RUN"
    rm -f "$RUN/PAUSE"
    # caffeinate keeps the Mac from idle-sleeping while training (closing the lid still sleeps it)
    # shellcheck disable=SC2086
    launch --data "$DATA" --model "$MODEL" --out "$RUN" --epochs "$EPOCHS" $EXTRA
    echo "Started $RUN (log: $RUN/train.log)"
    ;;
  resume)
    if running; then echo "Already running: $RUN"; exit 1; fi
    if [[ ! -f "$RUN/resume.pt" ]]; then echo "Nothing to resume in $RUN"; exit 1; fi
    check_disk
    rm -f "$RUN/PAUSE"
    launch --resume "$RUN"
    echo "Resumed $RUN"
    ;;
  pause)
    if ! running; then echo "Not running: $RUN"; exit 1; fi
    touch "$RUN/PAUSE"
    for _ in $(seq 1 600); do running || break; sleep 1; done
    if running; then echo "Still saving; check status in a minute"; else echo "Paused. Progress saved in $RUN/resume.pt"; fi
    ;;
  status)
    if running; then echo "RUNNING: $RUN"
    elif [[ -f "$RUN/results.json" ]]; then echo "FINISHED: $RUN"
    elif [[ -f "$RUN/train.log" ]] && tail -n 1 "$RUN/train.log" | grep -q "aused"; then echo "PAUSED: $RUN (resume to continue)"
    elif [[ -d "$RUN" ]]; then echo "STOPPED UNEXPECTEDLY: $RUN (see $RUN/console.log)"
    else echo "NOT STARTED: $RUN"; fi
    if [[ -f "$RUN/train.log" ]]; then
      grep -E "epoch|Paused|paused|Resuming|PDF report|Error|Traceback|out of memory|Out of GPU|GPU memory capped" "$RUN/train.log" | tail -n 8 || true
    fi
    ;;
  *) echo "usage: scripts/mac_run.sh start|pause|resume|status"; exit 2 ;;
esac
