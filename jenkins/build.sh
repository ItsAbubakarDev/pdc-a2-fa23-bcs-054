#!/usr/bin/env bash
# Jenkins Freestyle "Execute shell" build step - FA23-BCS-054 Food-101 retrain + redeploy pipeline.
#
# Jenkins provides WORKSPACE and BUILD_NUMBER. The Credentials Binding plugin provides:
#   KAGGLE_USERNAME + KAGGLE_KEY   (or KAGGLE_USERNAME + KAGGLE_API_TOKEN for the new token type)
#   DOCKERHUB_USER  + DOCKERHUB_TOKEN
# Optional job environment: APP_URL (default http://localhost:8000), APP_PORT (default 8000),
#   KAGGLE_BIN (default kaggle), PYTHON_BIN (default python3)
set -euo pipefail

ROLL=fa23-bcs-054
APP_URL="${APP_URL:-http://localhost:8000}"
APP_PORT="${APP_PORT:-8000}"
KAGGLE="${KAGGLE_BIN:-kaggle}"
PY="${PYTHON_BIN:-python3}"
KUSER="${KAGGLE_USERNAME:?KAGGLE_USERNAME is not set (Jenkins credentials binding)}"
BATCH_DS="$KUSER/$ROLL-batch"
CKPT_DS="$KUSER/$ROLL-checkpoint"
KERNEL="$KUSER/$ROLL-food101-train"
IMAGE="${DOCKERHUB_USER:?DOCKERHUB_USER is not set}/$ROLL-food101"
TAG="build-$BUILD_NUMBER"
CONTAINER=food101-app
KERNEL_TIMEOUT=2400                     # 40 minutes
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

step() { echo; echo "==================== $* ===================="; }
json_get() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

wait_dataset() {                        # wait until `kaggle datasets status` says ready
  local ds=$1 s
  sleep 15
  for _ in $(seq 1 90); do
    s=$($KAGGLE datasets status "$ds" 2>&1 | tail -n 1 | tr -d '[:space:]' | tr 'A-Z' 'a-z')
    echo "  dataset $ds status: $s"
    [ "$s" = "ready" ] && return 0
    [ "$s" = "error" ] && { echo "dataset processing failed"; return 1; }
    sleep 10
  done
  echo "dataset $ds was not ready after 15 minutes"; return 1
}

# ---------------------------------------------------------------------------------------------
step "1/5 Find the data batch added or changed by the latest commit"
git log -1 --format='commit %h by %an: %s'
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ 2>/dev/null | grep -E '\.csv$' | tail -n 1 || true)
if [ -z "$BATCH_FILE" ]; then
  echo "No new or changed batch file under data/ in the latest commit -> nothing to retrain. Done."
  exit 0
fi
BATCH_NAME=$(basename "$BATCH_FILE" .csv)
echo "batch: $BATCH_FILE ($(tail -n +2 "$BATCH_FILE" | grep -c . ) rows) -> name $BATCH_NAME"

echo "Uploading it as a new version of the private Kaggle dataset $BATCH_DS"
mkdir -p "$WORK/batch"
cp "$BATCH_FILE" "$WORK/batch/"
printf '{"batch": "%s", "file": "%s", "build": "%s", "commit": "%s"}\n' \
  "$BATCH_NAME" "$(basename "$BATCH_FILE")" "$TAG" "$(git rev-parse --short HEAD)" > "$WORK/batch/batch_info.json"
printf '{"title": "%s-batch", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$BATCH_DS" \
  > "$WORK/batch/dataset-metadata.json"
$KAGGLE datasets version -p "$WORK/batch" -m "$BATCH_NAME for $TAG"
wait_dataset "$BATCH_DS"

# ---------------------------------------------------------------------------------------------
step "2/5 Start the retraining on Kaggle (GPU T4 x2)"
"$PY" tools/stage_kernel.py "$WORK/kernel" --username "$KUSER" --build "$TAG" --batch "$BATCH_FILE"
cat "$WORK/kernel/kernel-metadata.json"
PUSH_OUT=$($KAGGLE kernels push -p "$WORK/kernel" --accelerator NvidiaTeslaT4 2>&1 || true)
echo "$PUSH_OUT"
case "$PUSH_OUT" in
  *"successfully pushed"*) ;;
  *) echo "ERROR: Kaggle did not accept the run (see the message above)"; exit 1 ;;
esac

# ---------------------------------------------------------------------------------------------
step "3/5 Poll the Kaggle run (timeout 40 minutes)"
START=$(date +%s); SEEN_ACTIVE=0
while true; do
  OUT=$($KAGGLE kernels status "$KERNEL" 2>&1 || true)
  ST=$(echo "$OUT" | sed -n 's/.*has status "\([^"]*\)".*/\1/p' | tr 'A-Z' 'a-z')
  EL=$(( $(date +%s) - START ))
  printf '  [%2dm%02ds] %s\n' $((EL / 60)) $((EL % 60)) "${ST:-$OUT}"
  case "$ST" in
    *queued*|*running*|*new_script*) SEEN_ACTIVE=1 ;;
    *complete*) if [ "$SEEN_ACTIVE" = 1 ] || [ "$EL" -gt 180 ]; then break; fi ;;   # not the previous run
    *error*|*cancel*)
      echo "$OUT"
      $KAGGLE kernels output "$KERNEL" -p "$WORK/out" -o -q >/dev/null 2>&1 || true
      tail -c 4000 "$WORK"/out/*.log 2>/dev/null || true
      echo "ERROR: the Kaggle run failed"; exit 1 ;;
  esac
  if [ "$EL" -ge "$KERNEL_TIMEOUT" ]; then echo "ERROR: Kaggle run did not finish within 40 minutes"; exit 1; fi
  sleep 30
done
echo "Kaggle run finished in $(( ($(date +%s) - START) / 60 )) min"

# ---------------------------------------------------------------------------------------------
step "4/5 Download model.pt and metrics.json"
$KAGGLE kernels output "$KERNEL" -p "$WORK/out" -o
for f in model.pt metrics.json; do [ -s "$WORK/out/$f" ] || { echo "ERROR: $f missing in kernel output"; exit 1; }; done
ls -la "$WORK/out"
grep -ohE '(GPU count: [^"\\]*|TEST top-1 accuracy[^"\\]*|FINISHED [^"\\]*|WARNING[^"\\]*)' "$WORK"/out/*.log 2>/dev/null | head -n 10 || true
cat "$WORK/out/metrics.json"; echo
NEW_VER=$(json_get "$WORK/out/metrics.json" model_version)
if [ "$NEW_VER" != "$TAG" ]; then echo "ERROR: kernel output is from $NEW_VER, expected $TAG"; exit 1; fi
NEW_ACC=$(json_get "$WORK/out/metrics.json" accuracy)

# ---------------------------------------------------------------------------------------------
step "5/5 Gate: compare with the running app"
CUR_JSON=$(curl -s --max-time 15 "$APP_URL/accuracy" || true)
CUR_ACC=$(printf '%s' "$CUR_JSON" | "$PY" -c '
import json, sys
try: print(float(json.load(sys.stdin)["accuracy"]))
except Exception: print(0.0)')
echo "new model: $NEW_ACC   running app ($APP_URL): $CUR_ACC   (0 = app down)"

if ! "$PY" -c 'import sys; sys.exit(0 if round(float(sys.argv[1]), 4) > round(float(sys.argv[2]), 4) else 1)' "$NEW_ACC" "$CUR_ACC"; then
  echo "New accuracy $NEW_ACC is not better than $CUR_ACC -> nothing is deployed."
  echo "model rejected"
  exit 0
fi

echo "New model is better ($NEW_ACC > $CUR_ACC) -> deploying $TAG"
echo "Uploading model.pt as a new version of the checkpoint dataset $CKPT_DS"
mkdir -p "$WORK/ckpt"
cp "$WORK/out/model.pt" "$WORK/out/metrics.json" "$WORK/ckpt/"
printf '{"title": "%s-checkpoint", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$CKPT_DS" \
  > "$WORK/ckpt/dataset-metadata.json"
$KAGGLE datasets version -p "$WORK/ckpt" -m "$TAG accuracy $NEW_ACC ($BATCH_NAME)" \
  || echo "WARNING: checkpoint upload failed; the next retrain starts from the previous checkpoint"

mkdir -p model
cp "$WORK/out/model.pt" "$WORK/out/metrics.json" model/
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker build -t "$IMAGE:$TAG" -t "$IMAGE:latest" .
docker push "$IMAGE:$TAG"
docker push "$IMAGE:latest"

docker rm -f "$CONTAINER" 2>/dev/null || true
docker run -d --name "$CONTAINER" --restart always -p "$APP_PORT:8000" "$IMAGE:$TAG"
for _ in $(seq 1 60); do
  LIVE=$(curl -s --max-time 5 "$APP_URL/accuracy" || true)
  case "$LIVE" in *"\"$TAG\""*) break ;; esac
  sleep 3
done
echo "live /accuracy: $LIVE"
case "$LIVE" in *"\"$TAG\""*) ;; *) echo "ERROR: the new container does not serve $TAG"; exit 1 ;; esac
docker image prune -f >/dev/null 2>&1 || true
echo "model deployed"
