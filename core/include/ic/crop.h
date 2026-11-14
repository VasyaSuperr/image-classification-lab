// Cropping an image to the object.
#pragma once

#include "ic/image.h"

namespace ic {
struct Rect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;

    bool Empty() const { return width <= 0 || height <= 0; }
};

enum class AutoCropMode {
    kObjectBounds,
    kCenterSquare,
};

// bounding box of the object or the centre square
Rect AutoCropBounds(const Image& image, AutoCropMode mode, int threshold);

Image Crop(const Image& image, const Rect& rect);

}
