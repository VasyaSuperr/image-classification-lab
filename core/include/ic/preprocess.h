// Basic image operations.
#pragma once

#include "ic/image.h"

namespace ic {
Image Resize(const Image& image, int width, int height);

Image ToGrayscale(const Image& image);

// stretches brightness over the whole range
Image EqualizeHistogram(const Image& image);

// moves the picture by whole pixels
Image Shift(const Image& image, int dx, int dy);

}
