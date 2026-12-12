#!/usr/bin/env bash
# Download only Food-101's meta/ files (a few MB, not the 5 GB of images) so split.py can run locally:
#   tools/fetch_meta.sh && python3 split.py config/FA23-BCS-054.json food-101-meta .
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE="${KAGGLE_BIN:-kaggle}"
mkdir -p food-101-meta/meta
T=""
for prefix in food-101/food-101/meta food-101/meta meta; do
  ok=1
  for f in classes.txt train.txt test.txt; do
    [ -n "$T" ] && rm -rf "$T"; T=$(mktemp -d)
    if $KAGGLE datasets download dansbecker/food-101 -f "$prefix/$f" -p "$T" -o -q >/dev/null 2>&1; then
      src=$(find "$T" -type f | head -n1)
      case "$src" in *.zip) (cd "$T" && unzip -o -q "$src") ; src=$(find "$T" -type f -name "$f" | head -n1) ;; esac
      cp "$src" "food-101-meta/meta/$f"
    else ok=0; break; fi
  done
  if [ $ok = 1 ]; then echo "meta files from $prefix -> food-101-meta/meta"; ls -la food-101-meta/meta; exit 0; fi
done
echo "Could not find meta/ in dansbecker/food-101. The first Kaggle run writes split/train.txt and split/test.txt anyway."
exit 1
