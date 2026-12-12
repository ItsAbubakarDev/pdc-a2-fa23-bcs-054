#!/usr/bin/env bash
# One-time Kaggle setup: creates the two PRIVATE datasets the training notebook reads.
#   <user>/fa23-bcs-054-batch       new data batches (Jenkins uploads a new version per batch)
#   <user>/fa23-bcs-054-checkpoint  model.pt + metrics.json of the deployed model
# Both start with a placeholder, so the first kernel run is the Part-I "first run".
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/common.sh
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT

mkdir -p "$T/batch" "$T/ckpt"
echo '{"batch": "none", "file": "", "build": "none"}' > "$T/batch/batch_info.json"
printf '{"title": "%s-batch", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$BATCH_DS" > "$T/batch/dataset-metadata.json"
echo "Checkpoint of the deployed Food-101 model (model.pt + metrics.json). Empty until the first training run." > "$T/ckpt/README.txt"
printf '{"title": "%s-checkpoint", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$CKPT_DS" > "$T/ckpt/dataset-metadata.json"

$KAGGLE datasets create -p "$T/batch"    # private by default
$KAGGLE datasets create -p "$T/ckpt"
for ds in "$BATCH_DS" "$CKPT_DS"; do
  for _ in $(seq 1 60); do s=$($KAGGLE datasets status "$ds" | tail -n1); echo "$ds: $s"; [ "$s" = ready ] && break; sleep 10; done
done
# write the real username into the committed kernel-metadata.json (shown in the report)
sed -i.bak "s/KAGGLE_USERNAME/$KAGGLE_USERNAME/g" kaggle/kernel-metadata.json && rm kaggle/kernel-metadata.json.bak
echo "Done. kaggle/kernel-metadata.json now uses $KAGGLE_USERNAME."
