#!/usr/bin/env bash
# Manual Kaggle runs (Jenkins does the retrains):
#   tools/push_kernel.sh first      Part-I training (15-20 epochs on train.txt, GPU T4 x2)
#   tools/push_kernel.sh benchmark  one epoch on 1 GPU and one on 2 GPUs (speedup for the report)
# Waits for the run, downloads the output to runs/<mode>-<time>/ and, for "first", copies
# model.pt + metrics.json into model/ and train.txt + test.txt into the repo root.
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/common.sh
MODE=${1:?usage: tools/push_kernel.sh first|benchmark}
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
OUT="runs/$MODE-$(date +%Y%m%d-%H%M%S)"
case "$MODE" in
  first)     "$PY" tools/stage_kernel.py "$STAGE" --username "$KAGGLE_USERNAME" --build build-0
             KERNEL="$KAGGLE_USERNAME/$ROLL-food101-train" ;;
  benchmark) "$PY" tools/stage_kernel.py "$STAGE" --username "$KAGGLE_USERNAME" --mode benchmark
             KERNEL="$KAGGLE_USERNAME/$ROLL-food101-bench" ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
PUSH_OUT=$($KAGGLE kernels push -p "$STAGE" --accelerator NvidiaTeslaT4 2>&1 || true)
echo "$PUSH_OUT"
case "$PUSH_OUT" in *"successfully pushed"*) ;; *) echo "ERROR: Kaggle did not accept the run"; exit 1 ;; esac
START=$(date +%s); SEEN=0
while true; do
  sleep 60
  ST=$($KAGGLE kernels status "$KERNEL" 2>&1 | sed -n 's/.*has status "\([^"]*\)".*/\1/p' | tr 'A-Z' 'a-z' || true)
  EL=$(( ($(date +%s) - START) / 60 ))
  echo "[$(date +%H:%M)] ${EL} min: ${ST:-?}"
  case "$ST" in
    *queued*|*running*) SEEN=1 ;;
    *complete*) [ "$SEEN" = 1 ] || [ "$EL" -ge 3 ] && break ;;
    *error*|*cancel*) echo "Kaggle run failed - see the log on kaggle.com/code/$KERNEL"; $KAGGLE kernels output "$KERNEL" -p "$OUT" -o -q || true; exit 1 ;;
  esac
done
mkdir -p "$OUT"
$KAGGLE kernels output "$KERNEL" -p "$OUT" -o
if [ "$MODE" = first ]; then
  cp "$OUT/model.pt" "$OUT/metrics.json" model/
  cp "$OUT/split/train.txt" "$OUT/split/test.txt" .
  cat model/metrics.json
else
  cat "$OUT/benchmark.json"
fi
echo; echo "output saved in $OUT"
