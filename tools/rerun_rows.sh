#!/usr/bin/env bash
# Re-measures chosen classifiers on every representation against the official test set
# and replaces their rows in an existing results CSV, leaving every other row as it was.
# Used after a change that affects some classifiers only, so the full matrix does not
# have to be run again.
#
#   tools/rerun_rows.sh <train-dir> <test-dir> <results.csv> "<benchmark options>" softmax svm
set -euo pipefail

train=$1
test=$2
csv=$3
options=$4
shift 4

tmp=$(mktemp -d)
for classifier in "$@"; do
    for features in raw hog colour pca; do
        # shellcheck disable=SC2086
        build-gpu/bin/Release/benchmark.exe "$train" --test "$test" $options \
            --classifier "$classifier" --features "$features" \
            --csv "$tmp/$classifier-$features.csv" > "$tmp/$classifier-$features.log" 2>&1
        echo "$classifier $features: $(grep '^accuracy' "$tmp/$classifier-$features.log")"
    done
done

python - "$csv" "$tmp" <<'PY'
import csv, glob, sys
target, folder = sys.argv[1], sys.argv[2]
with open(target, newline="") as f:
    rows = list(csv.DictReader(f))
    fields = list(rows[0].keys())
fresh = {}
for path in glob.glob(folder + "/*.csv"):
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            fresh[(row["features"], row["classifier"])] = row
replaced = 0
for i, row in enumerate(rows):
    key = (row["features"], row["classifier"])
    if key in fresh:
        rows[i] = fresh[key]
        replaced += 1
with open(target, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print(f"replaced {replaced} rows in {target}")
PY
rm -rf "$tmp"
