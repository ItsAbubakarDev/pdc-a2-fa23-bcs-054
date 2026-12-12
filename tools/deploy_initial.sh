#!/usr/bin/env bash
# Part-I deployment of the first model (after tools/push_kernel.sh first):
#  1) uploads model/model.pt + model/metrics.json as the first version of the checkpoint dataset
#  2) builds the image for the VM's CPU type and pushes :latest and :<model_version> (e.g. :build-0)
# Needs: docker login done, DOCKERHUB_USER set. PLATFORM defaults to linux/amd64 (AWS t3/Azure B-series);
# use PLATFORM=linux/arm64 for an ARM VM (AWS t4g, Oracle Ampere).
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/common.sh
: "${DOCKERHUB_USER:?export DOCKERHUB_USER=<your docker hub username>}"
PLATFORM="${PLATFORM:-linux/amd64}"
IMAGE="$DOCKERHUB_USER/$ROLL-food101"
for f in model/model.pt model/metrics.json; do [ -s "$f" ] || { echo "$f missing - run tools/push_kernel.sh first"; exit 1; }; done
VERSION=$("$PY" -c 'import json; print(json.load(open("model/metrics.json"))["model_version"])')

T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cp model/model.pt model/metrics.json "$T/"
printf '{"title": "%s-checkpoint", "id": "%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$ROLL" "$CKPT_DS" > "$T/dataset-metadata.json"
$KAGGLE datasets version -p "$T" -m "first model $VERSION"

docker buildx build --platform "$PLATFORM" -t "$IMAGE:latest" -t "$IMAGE:$VERSION" --push .
echo
echo "Pushed $IMAGE:latest and $IMAGE:$VERSION. On the VM run:"
echo "  docker run -d --name food101-app --restart always -p 8000:8000 $IMAGE:latest"
