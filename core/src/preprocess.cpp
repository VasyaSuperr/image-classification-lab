// Resize, greyscale, histogram equalisation, shift.
#include "ic/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace ic {
namespace {
const std::uint8_t* PixelAt(const Image& image, int x, int y) {
    const std::size_t index =
        (static_cast<std::size_t>(y) * image.width + x) * image.channels;
    return image.pixels.data() + index;
}

}

// bilinear
Image Resize(const Image& image, int width, int height) {
    Image resized;
    if (image.Empty() || width <= 0 || height <= 0) {
        return resized;
    }

    resized.width = width;
    resized.height = height;
    resized.channels = image.channels;
    resized.pixels.resize(static_cast<std::size_t>(width) * height * image.channels);

    const float x_ratio = static_cast<float>(image.width) / static_cast<float>(width);
    const float y_ratio = static_cast<float>(image.height) / static_cast<float>(height);

    for (int y = 0; y < height; ++y) {
        const float src_y = std::max(0.0f, (static_cast<float>(y) + 0.5f) * y_ratio - 0.5f);
        const int y0 = static_cast<int>(src_y);
        const int y1 = std::min(y0 + 1, image.height - 1);
        const float wy = src_y - static_cast<float>(y0);

        for (int x = 0; x < width; ++x) {
            const float src_x =
                std::max(0.0f, (static_cast<float>(x) + 0.5f) * x_ratio - 0.5f);
            const int x0 = static_cast<int>(src_x);
            const int x1 = std::min(x0 + 1, image.width - 1);
            const float wx = src_x - static_cast<float>(x0);

            const std::uint8_t* p00 = PixelAt(image, x0, y0);
            const std::uint8_t* p10 = PixelAt(image, x1, y0);
            const std::uint8_t* p01 = PixelAt(image, x0, y1);
            const std::uint8_t* p11 = PixelAt(image, x1, y1);

            std::uint8_t* dst = resized.pixels.data() +
                                (static_cast<std::size_t>(y) * width + x) * image.channels;

            for (int c = 0; c < image.channels; ++c) {
                const float top = p00[c] * (1.0f - wx) + p10[c] * wx;
                const float bottom = p01[c] * (1.0f - wx) + p11[c] * wx;
                const float value = top * (1.0f - wy) + bottom * wy;
                dst[c] = static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0f, 255.0f)));
            }
        }
    }

    return resized;
}

Image ToGrayscale(const Image& image) {
    if (image.Empty() || image.channels == 1) {
        return image;
    }

    Image grey;
    grey.width = image.width;
    grey.height = image.height;
    grey.channels = 1;
    grey.pixels.resize(static_cast<std::size_t>(image.width) * image.height);

    const std::size_t count = grey.pixels.size();
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint8_t* src = image.pixels.data() + i * image.channels;
        if (image.channels >= 3) {
            grey.pixels[i] =
                static_cast<std::uint8_t>((src[0] * 299 + src[1] * 587 + src[2] * 114) / 1000);
        } else {
            grey.pixels[i] = src[0];
        }
    }

    return grey;
}

// through the cumulative histogram, so the darkest pixel becomes 0
Image EqualizeHistogram(const Image& image) {
    if (image.Empty()) {
        return image;
    }

    Image result = image;
    const std::size_t pixel_count = static_cast<std::size_t>(image.width) * image.height;

    for (int c = 0; c < image.channels; ++c) {
        std::array<std::size_t, 256> histogram{};
        for (std::size_t i = 0; i < pixel_count; ++i) {
            ++histogram[image.pixels[i * image.channels + c]];
        }

        std::size_t darkest = 0;
        for (const std::size_t count : histogram) {
            if (count > 0) {
                darkest = count;
                break;
            }
        }
        if (darkest == pixel_count) {
            continue;
        }

        std::array<std::uint8_t, 256> lookup{};
        std::size_t cumulative = 0;
        for (int value = 0; value < 256; ++value) {
            cumulative += histogram[value];
            lookup[value] = cumulative < darkest
                                ? 0
                                : static_cast<std::uint8_t>((255 * (cumulative - darkest) +
                                                             (pixel_count - darkest) / 2) /
                                                            (pixel_count - darkest));
        }

        for (std::size_t i = 0; i < pixel_count; ++i) {
            std::uint8_t& target = result.pixels[i * image.channels + c];
            target = lookup[target];
        }
    }

    return result;
}

Image Shift(const Image& image, int dx, int dy) {
    Image result = image;
    if (image.Empty()) {
        return result;
    }
    const std::size_t channels = static_cast<std::size_t>(image.channels);
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            const int from_x = x - dx;
            const int from_y = y - dy;
            const bool inside = from_x >= 0 && from_x < image.width && from_y >= 0 && from_y < image.height;
            const std::size_t to = (static_cast<std::size_t>(y) * image.width + x) * channels;
            const std::size_t from =
                inside ? (static_cast<std::size_t>(from_y) * image.width + from_x) * channels : 0;
            for (std::size_t c = 0; c < channels; ++c) {
                result.pixels[to + c] = image.pixels[from + c];
            }
        }
    }
    return result;
}

}
