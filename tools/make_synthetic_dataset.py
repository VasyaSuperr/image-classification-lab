"""Builds the synthetic dataset the measurements in DESIGN.md are taken on.

A real dataset cannot go in the repository and a downloaded one cannot be pinned, so
the benchmark numbers would be impossible for anyone else to reproduce. This script
writes the images instead, from a fixed seed, which makes every table in the document
repeatable on another machine.

The classes are deliberately not trivially separable: each shape is drawn at a random
position, size, rotation and colour, on a noisy background, so a classifier has to use
the shape rather than the average brightness.

    python tools/make_synthetic_dataset.py --out data/shapes --per-class 400
"""

import argparse
import math
import os

import numpy as np
from PIL import Image

CLASSES = ["circle", "square", "triangle", "cross", "ring"]


def draw_shape(kind, size, rng):
    """One image as a float array in [0, 1], shaped (size, size, 3)."""

    # The background is noise around a random grey. A flat background would let a
    # classifier separate the classes on brightness alone and the benchmark would
    # measure nothing.
    base = rng.uniform(0.15, 0.45)
    image = np.clip(rng.normal(base, 0.09, (size, size, 3)), 0.0, 1.0)

    colour = rng.uniform(0.55, 1.0, 3)
    centre_x = rng.uniform(size * 0.35, size * 0.65)
    centre_y = rng.uniform(size * 0.35, size * 0.65)
    radius = rng.uniform(size * 0.18, size * 0.32)
    angle = rng.uniform(0.0, 2.0 * math.pi)

    ys, xs = np.mgrid[0:size, 0:size]
    dx = xs - centre_x
    dy = ys - centre_y

    # Rotating the coordinates rather than the drawn shape keeps every shape exact at
    # any angle, with no resampling to blur the edges.
    rx = dx * math.cos(angle) + dy * math.sin(angle)
    ry = -dx * math.sin(angle) + dy * math.cos(angle)
    distance = np.sqrt(rx * rx + ry * ry)

    if kind == "circle":
        mask = distance <= radius
    elif kind == "square":
        mask = (np.abs(rx) <= radius * 0.85) & (np.abs(ry) <= radius * 0.85)
    elif kind == "triangle":
        # Three half planes, which is the whole definition of a triangle.
        mask = (ry <= radius * 0.8) & (ry >= -radius * 1.6 + np.abs(rx) * 2.2)
    elif kind == "cross":
        arm = radius * 0.30
        mask = ((np.abs(rx) <= arm) & (np.abs(ry) <= radius)) | (
            (np.abs(ry) <= arm) & (np.abs(rx) <= radius)
        )
    else:  # ring
        mask = (distance <= radius) & (distance >= radius * 0.55)

    image[mask] = np.clip(colour + rng.normal(0.0, 0.06, (int(mask.sum()), 3)), 0.0, 1.0)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/shapes", help="output folder")
    parser.add_argument("--per-class", type=int, default=400, help="images per class")
    parser.add_argument("--size", type=int, default=32, help="image side in pixels")
    parser.add_argument("--classes", type=int, default=len(CLASSES), help="how many classes")
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()

    rng = np.random.default_rng(arguments.seed)
    kinds = CLASSES[: max(2, min(arguments.classes, len(CLASSES)))]

    for kind in kinds:
        folder = os.path.join(arguments.out, kind)
        os.makedirs(folder, exist_ok=True)
        for index in range(arguments.per_class):
            pixels = draw_shape(kind, arguments.size, rng)
            Image.fromarray((pixels * 255.0).astype(np.uint8)).save(
                os.path.join(folder, "%s_%04d.png" % (kind, index))
            )

    total = len(kinds) * arguments.per_class
    print("Wrote %d images in %d classes to %s" % (total, len(kinds), arguments.out))


if __name__ == "__main__":
    main()
