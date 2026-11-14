// Automatic cropping.
#include "ic/crop.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ic {
namespace {
int Luminance(const Image& image, int x, int y) {
    const std::size_t index =
        (static_cast<std::size_t>(y) * image.width + x) * image.channels;
    const std::uint8_t* pixel = image.pixels.data() + index;

    if (image.channels >= 3) {
        return (pixel[0] * 299 + pixel[1] * 587 + pixel[2] * 114) / 1000;
    }
    return pixel[0];
}

// the background is taken to be what the border looks like
int BorderLuminance(const Image& image) {
    long long sum = 0;
    int count = 0;

    for (int x = 0; x < image.width; ++x) {
        sum += Luminance(image, x, 0);
        sum += Luminance(image, x, image.height - 1);
        count += 2;
    }
    for (int y = 1; y + 1 < image.height; ++y) {
        sum += Luminance(image, 0, y);
        sum += Luminance(image, image.width - 1, y);
        count += 2;
    }

    return static_cast<int>(sum / count);
}

// box around the pixels that differ from the background
Rect ObjectBounds(const Image& image, int threshold) {
    const Rect whole{0, 0, image.width, image.height};
    const int background = BorderLuminance(image);

    std::vector<std::uint8_t> mask(static_cast<std::size_t>(image.width) * image.height, 0);
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            mask[static_cast<std::size_t>(y) * image.width + x] =
                std::abs(Luminance(image, x, y) - background) > threshold ? 1 : 0;
        }
    }

    const auto has_neighbour = [&](int x, int y) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = x + dx;
                const int ny = y + dy;
                if ((dx != 0 || dy != 0) && nx >= 0 && ny >= 0 && nx < image.width &&
                    ny < image.height && mask[static_cast<std::size_t>(ny) * image.width + nx]) {
                    return true;
                }
            }
        }
        return false;
    };

    int min_x = image.width;
    int min_y = image.height;
    int max_x = -1;
    int max_y = -1;

    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            if (!mask[static_cast<std::size_t>(y) * image.width + x] || !has_neighbour(x, y)) {
                continue;
            }
            min_x = std::min(min_x, x);
            min_y = std::min(min_y, y);
            max_x = std::max(max_x, x);
            max_y = std::max(max_y, y);
        }
    }

    if (max_x < 0) {
        return whole;
    }
    return Rect{min_x, min_y, max_x - min_x + 1, max_y - min_y + 1};
}

Rect CenterSquare(const Image& image) {
    const int side = std::min(image.width, image.height);
    return Rect{(image.width - side) / 2, (image.height - side) / 2, side, side};
}

}

Rect AutoCropBounds(const Image& image, AutoCropMode mode, int threshold) {
    if (image.Empty()) {
        return Rect{};
    }
    if (mode == AutoCropMode::kCenterSquare) {
        return CenterSquare(image);
    }
    return ObjectBounds(image, threshold);
}

Image Crop(const Image& image, const Rect& rect) {
    Image cropped;
    if (image.Empty()) {
        return cropped;
    }

    const int x0 = std::clamp(rect.x, 0, image.width);
    const int y0 = std::clamp(rect.y, 0, image.height);
    const int x1 = std::clamp(rect.x + rect.width, x0, image.width);
    const int y1 = std::clamp(rect.y + rect.height, y0, image.height);
    if (x1 <= x0 || y1 <= y0) {
        return cropped;
    }

    cropped.width = x1 - x0;
    cropped.height = y1 - y0;
    cropped.channels = image.channels;
    cropped.pixels.resize(static_cast<std::size_t>(cropped.width) * cropped.height *
                          cropped.channels);

    const std::size_t row_bytes = static_cast<std::size_t>(cropped.width) * image.channels;
    for (int y = 0; y < cropped.height; ++y) {
        const std::size_t src =
            (static_cast<std::size_t>(y0 + y) * image.width + x0) * image.channels;
        const std::size_t dst = static_cast<std::size_t>(y) * row_bytes;
        std::copy_n(image.pixels.begin() + src, row_bytes, cropped.pixels.begin() + dst);
    }

    return cropped;
}

}
