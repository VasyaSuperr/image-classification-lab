#!/usr/bin/env bash
# Chooses the settings that were once chosen on the CIFAR-10 test set, this time on a
# validation part of the training data, so the test set is not looked at while choosing.
#
#   training batches 1-4 (40 000 images)  -> train
#   training batch 5     (10 000 images)  -> validation
#
# Every candidate is trained on the first and measured on the second. The official test
# set takes no part here; the chosen values are measured on it once, afterwards.
#
#   tools/validate_cifar.sh <results-dir>
set -euo pipefail

out=${1:-results/validation}
mkdir -p "$out" data/cifar10-train40 data/cifar10-val
for b in 1 2 3 4; do
    cp -u data/cifar10/data_batch_$b.bin data/cifar10-train40/
done
cp -u data/cifar10/data_batch_5.bin data/cifar10-val/
cp -u data/cifar10/batches.meta.txt data/cifar10-train40/
cp -u data/cifar10/batches.meta.txt data/cifar10-val/

run() {
    local name=$1
    shift
    if [ -s "$out/$name.log" ] && grep -q '^accuracy' "$out/$name.log"; then
        echo "$name: $(grep '^accuracy' "$out/$name.log") (already measured)"
        return
    fi
    build-gpu/bin/Release/benchmark.exe data/cifar10-train40 --test data/cifar10-val "$@" > "$out/$name.log" 2>&1
    echo "$name: $(grep '^accuracy' "$out/$name.log")"
}

# The relative step of softmax regression and the linear SVM, on raw pixels: the same
# five values each that were once tried on the test set.
for lr in 0.1 0.3 1 3 10; do
    run "softmax_raw_lr$lr" --classifier softmax --features raw --lr "$lr"
done
for lr in 0.003 0.01 0.03 0.1 0.3; do
    run "svm_raw_lr$lr" --classifier svm --features raw --lr "$lr"
done

# The CNN: with and without its hidden layer, at three learning rates; 16/32 filters,
# momentum 0.9 and 15 epochs as in the official table, no augmentation.
for hidden in 0 128; do
    for lr in 0.001 0.003 0.01; do
        run "cnn_h${hidden}_lr$lr" --classifier cnn --features raw --hidden "$hidden" --lr "$lr"
    done
done
