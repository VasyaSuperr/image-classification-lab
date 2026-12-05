"""Cross-check the hand-written classifiers against scikit-learn.

The point is not to match scikit-learn digit for digit. Its linear models use far
better optimisers than plain gradient descent, so it will often come out ahead. The
point is to show that each hand-written classifier lands in the same region as a
reference implementation given identical input, because a subtle mistake in a fit or
a distance function does not crash - it quietly costs a few points of accuracy.

Both sides read the same feature matrix and the same fold assignment, exported by
the C++ tool, so nothing here re-implements preprocessing or feature extraction and
any difference is down to the classifier alone.

Usage:
    benchmark.exe <dataset> --folds 5 --features hog --export-features features.icfm
    benchmark.exe <dataset> --folds 5 --csv ours.csv
    python tools/verify_with_sklearn.py features.icfm --ours ours.csv --features HOG
"""

import argparse
import csv
import struct
import sys
import time

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: F401
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import PredefinedSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

MAGIC = b"ICFM"


def read_features(path):
    """Reads the matrix the C++ side exported."""
    with open(path, "rb") as handle:
        if handle.read(4) != MAGIC:
            raise ValueError(f"{path} is not a feature export")

        version, rows, columns, class_count = struct.unpack("<IIII", handle.read(16))
        if version != 1:
            raise ValueError(f"unsupported export version {version}")

        folds = np.frombuffer(handle.read(rows * 4), dtype="<i4")
        labels = np.frombuffer(handle.read(rows * 4), dtype="<i4")
        data = np.frombuffer(handle.read(rows * columns * 4), dtype="<f4")
        data = data.reshape(rows, columns)

        (name_count,) = struct.unpack("<I", handle.read(4))
        names = []
        for _ in range(name_count):
            (length,) = struct.unpack("<I", handle.read(4))
            names.append(handle.read(length).decode("utf-8"))

    return data, labels.astype(np.int64), folds.astype(np.int64), names, class_count


def build_mlp(solver, seed, epochs, hidden):
    """adam: scikit-learn's default optimiser. sgd: the same training as ours - plain
    mini-batch SGD, no momentum, constant step 0.05, batch 32, all epochs run. scikit-learn
    divides the L2 term by the batch size, so alpha = our l2 (1e-4) x 32."""
    if solver == "sgd":
        return MLPClassifier(
            hidden_layer_sizes=hidden, solver="sgd", learning_rate="constant",
            learning_rate_init=0.05, momentum=0.0, batch_size=32, alpha=1e-4 * 32,
            max_iter=epochs, n_iter_no_change=epochs + 1, tol=0.0, random_state=seed,
        )
    return MLPClassifier(
        hidden_layer_sizes=hidden, max_iter=epochs, random_state=seed, learning_rate_init=0.05,
    )


def build_models(k, seed, epochs, hidden, trees, depth, solver="adam"):
    """scikit-learn stand-ins, named exactly as the C++ side names them."""
    return {
        "k-NN": KNeighborsClassifier(n_neighbors=k, metric="euclidean"),
        "Nearest centroid": NearestCentroid(),
        "Naive Bayes": GaussianNB(var_smoothing=1e-3),
        "Softmax": LogisticRegression(max_iter=1000, random_state=seed),
        "Linear SVM": LinearSVC(C=1.0, max_iter=5000, random_state=seed),
        "Decision tree": DecisionTreeClassifier(max_depth=depth, random_state=seed),
        "Random forest": RandomForestClassifier(
            n_estimators=trees, max_depth=depth, random_state=seed, n_jobs=-1
        ),
        "MLP": build_mlp(solver, seed, epochs, hidden),
    }


def evaluate(model, data, labels, splitter):
    """Runs the same folds the C++ side ran and pools the predictions."""
    predicted = np.empty_like(labels)
    fitted = 0.0

    for train_index, test_index in splitter.split(data):
        started = time.perf_counter()
        model.fit(data[train_index], labels[train_index])
        fitted += (time.perf_counter() - started) * 1000.0
        predicted[test_index] = model.predict(data[test_index])

    return (
        accuracy_score(labels, predicted),
        f1_score(labels, predicted, average="macro", zero_division=0),
        fitted,
    )


def read_ours(path, feature_name):
    """Pulls our own accuracies for one representation out of the benchmark CSV."""
    if not path:
        return {}

    ours = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("features") != feature_name:
                continue
            try:
                ours[row["classifier"]] = float(row["accuracy"])
            except (KeyError, ValueError):
                continue
    return ours


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", help="the .icfm file exported by benchmark.exe")
    parser.add_argument("--ours", help="benchmark CSV to compare against")
    parser.add_argument(
        "--features-name",
        default="HOG",
        help="which representation the export holds, as named in the CSV",
    )
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--trees", type=int, default=25)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--csv", help="write the comparison as CSV")
    parser.add_argument("--mlp-solver", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--only", help="run just this classifier, e.g. MLP")
    arguments = parser.parse_args()

    data, labels, folds, names, class_count = read_features(arguments.features)
    splitter = PredefinedSplit(folds)

    print(f"{data.shape[0]} samples x {data.shape[1]} features, {class_count} classes")
    print(f"{splitter.get_n_splits()} fold(s), classes: {', '.join(names)}\n")

    ours = read_ours(arguments.ours, arguments.features_name)
    models = build_models(
        arguments.k, arguments.seed, arguments.epochs,
        (arguments.hidden,), arguments.trees, arguments.depth, arguments.mlp_solver,
    )
    if arguments.only:
        models = {arguments.only: models[arguments.only]}

    header = f"{'Classifier':<18}{'sklearn':>10}{'ours':>10}{'delta':>10}{'F1':>10}{'fit ms':>10}"
    print(header)
    print("-" * len(header))

    rows = []
    worst = 0.0

    for name, model in models.items():
        try:
            accuracy, macro_f1, fit_ms = evaluate(model, data, labels, splitter)
        except Exception as error:  # noqa: BLE001 - report and carry on
            print(f"{name:<18}{'failed':>10}   {error}")
            continue

        mine = ours.get(name)
        if mine is None:
            delta_text = "-"
        else:
            delta = mine - accuracy
            worst = max(worst, abs(delta))
            delta_text = f"{delta:+.3f}"

        print(
            f"{name:<18}{accuracy:>10.3f}"
            f"{(f'{mine:.3f}' if mine is not None else '-'):>10}"
            f"{delta_text:>10}{macro_f1:>10.3f}{fit_ms:>10.1f}"
        )
        rows.append([name, f"{accuracy:.4f}",
                     f"{mine:.4f}" if mine is not None else "",
                     f"{mine - accuracy:.4f}" if mine is not None else "",
                     f"{macro_f1:.4f}", f"{fit_ms:.1f}"])

    if arguments.csv:
        with open(arguments.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["classifier", "sklearn_accuracy", "our_accuracy",
                             "delta", "sklearn_macro_f1", "sklearn_fit_ms"])
            writer.writerows(rows)
        print(f"\nWrote {arguments.csv}")

    if ours:
        print(f"\nLargest gap: {worst:.3f}")
        if worst > 0.10:
            print("A gap above 0.10 is worth investigating: at that size it is more")
            print("likely a mistake in the implementation than a difference in the")
            print("optimiser or in default hyperparameters.")
            return 1
        print("Every classifier is within 0.10 of its reference.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
