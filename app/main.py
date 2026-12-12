"""FA23-BCS-054 Food-101 classifier - FastAPI service.

GET  /accuracy  -> the metrics.json written by the training run that produced the served model
POST /predict   -> multipart field "image" -> {"label": "<food-101 class>", "confidence": 0.93}
"""
import io
import json
import os
import threading
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[1] / "model"))
REQUIRED = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

torch.set_num_threads(max(1, os.cpu_count() or 1))
METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())
_ckpt = torch.load(MODEL_DIR / "model.pt", map_location="cpu")
CLASSES = list(_ckpt["classes"])


def build_model(arch, num_classes):
    m = torchvision.models.get_model(arch, weights=None)
    if isinstance(getattr(m, "fc", None), nn.Linear):
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif isinstance(getattr(m, "classifier", None), nn.Sequential):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    return m


MODEL = build_model(_ckpt["arch"], len(CLASSES))
MODEL.load_state_dict(_ckpt["state_dict"])
MODEL.eval()
del _ckpt
# same preprocessing as the test-set evaluation in kaggle/train.py
TRANSFORM = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                       T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
_LOCK = threading.Lock()

app = FastAPI(title="FA23-BCS-054 Food-101 classifier", version=str(METRICS.get("model_version")))


@app.get("/")
def root():
    return {"service": "food-101 classifier", "student_id": METRICS["student_id"],
            "model_version": METRICS["model_version"], "endpoints": ["GET /accuracy", "POST /predict"]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in REQUIRED}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    data = image.file.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="field 'image' is not a readable image")
    x = TRANSFORM(img).unsqueeze(0)
    with _LOCK, torch.inference_mode():
        probs = MODEL(x).softmax(dim=1)[0]
    conf, idx = probs.max(dim=0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
