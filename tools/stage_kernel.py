#!/usr/bin/env python3
"""Prepare a folder for `kaggle kernels push`: copies kaggle/train.py and kaggle/kernel-metadata.json,
fills in the Kaggle username, and injects the build tag (and a copy of the batch CSV) into train.py.

  python3 tools/stage_kernel.py OUT_DIR --username U [--build build-17] [--batch data/batch_01.csv]
                                        [--mode auto|benchmark]

The injected copy of the batch lets train.py check that Kaggle attached the batch dataset version
uploaded by this build, and fall back to the embedded copy if it did not (stale dataset mount).
"""
import argparse, base64, gzip, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--username", required=True)
    ap.add_argument("--build", default=None)
    ap.add_argument("--batch", default=None)
    ap.add_argument("--mode", default="auto", choices=["auto", "benchmark"])
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    injected = {}
    if a.build:
        injected["build"] = a.build
    if a.batch:
        data = Path(a.batch).read_bytes()
        injected["batch_name"] = Path(a.batch).stem
        injected["batch_csv_gz_b64"] = base64.b64encode(gzip.compress(data, 9)).decode()

    src = (ROOT / "kaggle" / "train.py").read_text()
    src, n1 = re.subn(r'^RUN_MODE = "auto"', f'RUN_MODE = "{a.mode}"', src, count=1, flags=re.M)
    src, n2 = re.subn(r"^INJECTED = \{\}", lambda _: "INJECTED = " + json.dumps(injected), src, count=1, flags=re.M)
    assert n1 == 1 and n2 == 1, "train.py placeholders not found"
    (out / "train.py").write_text(src)

    meta_text = (ROOT / "kaggle" / "kernel-metadata.json").read_text().replace("KAGGLE_USERNAME", a.username)
    meta = json.loads(meta_text)
    meta["id"] = re.sub(r"^[^/]+/", a.username + "/", meta["id"])
    if a.mode == "benchmark":                  # separate notebook, so it never replaces the model output
        meta["id"] = meta["id"].replace("-train", "-bench")
        meta["title"] = meta["title"].replace("-train", "-bench")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"staged {meta['id']} in {out} (mode={a.mode}, build={a.build}, batch={injected.get('batch_name')})")


if __name__ == "__main__":
    main()
