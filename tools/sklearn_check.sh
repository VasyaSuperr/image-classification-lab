#!/usr/bin/env bash
# Runs the scikit-learn cross-check on one dataset: exports the feature matrix and the
# fold assignment, measures every classical classifier on exactly those folds, and hands
# both to tools/verify_with_sklearn.py. The CNN is left out: it needs the pixel grid,
# not a feature matrix, and scikit-learn has no counterpart to compare it with.
#
#   tools/sklearn_check.sh <dataset-dir> <name> "<benchmark options>"
set -euo pipefail

dataset=$1
name=$2
options=$3
out=results/sklearn_$name
mkdir -p "$out"

# shellcheck disable=SC2086
build-gpu/bin/Release/benchmark.exe "$dataset" $options --folds 5 --features hog \
    --export-features "$out/features.icfm" > /dev/null

first=1
for classifier in knn centroid bayes softmax svm tree forest mlp; do
    # shellcheck disable=SC2086
    build-gpu/bin/Release/benchmark.exe "$dataset" $options --folds 5 --features hog \
        --classifier "$classifier" --csv "$out/$classifier.csv" > /dev/null
    if [ $first -eq 1 ]; then
        cat "$out/$classifier.csv" > "$out/ours.csv"
        first=0
    else
        tail -n +2 "$out/$classifier.csv" >> "$out/ours.csv"
    fi
done

python tools/verify_with_sklearn.py "$out/features.icfm" --ours "$out/ours.csv" \
    --features HOG --csv "$out/comparison.csv"
