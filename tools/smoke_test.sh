#!/usr/bin/env bash
# Local CPU smoke test of the whole code path with a tiny fake Food-101 (no GPU, no Kaggle needed):
#   first run (2 DDP processes on CPU/gloo) -> retrain with a batch -> benchmark -> web app.
# Usage: PY=/path/to/python tools/smoke_test.sh   (python needs torch, torchvision, fastapi, httpx)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
export F101_SMOKE=1 F101_INPUT="$T/input" F101_TMP="$T/tmp" F101_LOADER_WORKERS=1

"$PY" - "$T" <<'EOF'
import random, sys
from pathlib import Path
from PIL import Image
t = Path(sys.argv[1]); food = t / "input/food-101/food-101"
classes = ["apple_pie", "baby_back_ribs", "baklava"]
colors = [(200, 60, 40), (60, 160, 60), (50, 70, 200)]
(food / "meta").mkdir(parents=True)
tr, te = [], []
for c, col in zip(classes, colors):
    (food / "images" / c).mkdir(parents=True)
    for i in range(20):
        rnd = random.Random(i)
        img = Image.new("RGB", (120 + 7 * i, 100), tuple(max(0, min(255, v + rnd.randint(-30, 30))) for v in col))
        img.save(food / "images" / c / f"{1000 + i}.jpg")
        (tr if i < 15 else te).append(f"{c}/{1000 + i}")
(food / "meta/classes.txt").write_text("\n".join(classes) + "\n")
(food / "meta/train.txt").write_text("\n".join(tr) + "\n")
(food / "meta/test.txt").write_text("\n".join(te) + "\n")
b = t / "input/fa23-bcs-054-batch"; b.mkdir(parents=True)
(b / "batch_info.json").write_text('{"batch": "none"}')
(t / "input/fa23-bcs-054-checkpoint").mkdir(parents=True)
(t / "input/fa23-bcs-054-checkpoint/README.txt").write_text("placeholder")
print("fake dataset ready")
EOF

echo "### 1) first run"
mkdir -p "$T/w1"; F101_WORK="$T/w1" "$PY" "$ROOT/kaggle/train.py"
cat "$T/w1/metrics.json"

echo "### 2) retrain with a batch (stale mounted batch -> embedded copy)"
cp "$T/w1/model.pt" "$T/w1/metrics.json" "$T/input/fa23-bcs-054-checkpoint/"
mkdir -p "$T/stage" "$T/w2"
printf 'image_id,label\napple_pie/1018,apple_pie\nbaklava/1019,baklava\nbaklava/1003,baklava\nnot_a_class/1,not_a_class\n' > "$T/batch_smoke.csv"
"$PY" "$ROOT/tools/stage_kernel.py" "$T/stage" --username tester --build build-7 --batch "$T/batch_smoke.csv"
F101_WORK="$T/w2" "$PY" "$T/stage/train.py"
cat "$T/w2/metrics.json"

echo "### 3) benchmark mode"
mkdir -p "$T/w3"; F101_WORK="$T/w3" F101_RUN_MODE=benchmark "$PY" "$ROOT/kaggle/train.py"
cat "$T/w3/benchmark.json"

echo "### 4) web app"
mkdir -p "$T/model"; cp "$T/w2/model.pt" "$T/w2/metrics.json" "$T/model/"
cd "$ROOT"
MODEL_DIR="$T/model" "$PY" - "$T" <<'EOF'
import sys
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app
c = TestClient(app)
r = c.get("/accuracy"); print("GET /accuracy", r.status_code, r.json())
assert set(r.json()) == {"accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"}
img = Path(sys.argv[1]) / "input/food-101/food-101/images/baklava/1017.jpg"
r = c.post("/predict", files={"image": ("x.jpg", img.read_bytes(), "image/jpeg")}); print("POST /predict", r.status_code, r.json())
assert r.status_code == 200 and 0 <= r.json()["confidence"] <= 1
r = c.post("/predict", files={"image": ("x.txt", b"not an image", "text/plain")}); print("bad image ->", r.status_code)
assert r.status_code == 400
EOF
echo "SMOKE TEST PASSED"
