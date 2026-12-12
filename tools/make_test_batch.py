#!/usr/bin/env python3
"""Make a self-test batch from your own train.txt (never from test.txt) to test the Jenkins loop.
  python3 tools/make_test_batch.py --name batch_selftest_01 --n 1000
Then: git add data/<name>.csv && git commit -m "add <name>" && git push"""
import argparse, random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="batch_selftest_01")
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--seed", type=int, default=None)
a = ap.parse_args()
root = Path(__file__).resolve().parents[1]
ids = [l.strip() for l in (root / "train.txt").read_text().splitlines() if l.strip()]
rows = random.Random(a.seed).sample(ids, a.n)
out = root / "data" / f"{a.name}.csv"
out.write_text("image_id,label\n" + "".join(f"{i},{i.split('/')[0]}\n" for i in rows))
print(f"wrote {out} ({a.n} rows)")
