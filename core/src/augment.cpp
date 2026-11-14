// Random image variants.
#include "ic/augment.h"

#include <algorithm>
#include <cmath>

namespace ic {
namespace {
// bilinear sample; outside the image the edge pixel repeats
float SampleClamped(const Image& image, float x, float y, int channel) {
    const float cx = std::clamp(x, 0.0f, static_cast<float>(image.width - 1));
    const float cy = std::clamp(y, 0.0f, static_cast<float>(image.height - 1));

    const int x0 = static_cast<int>(cx);
    const int y0 = static_cast<int>(cy);
    const int x1 = std::min(x0 + 1, image.width - 1);
    const int y1 = std::min(y0 + 1, image.height - 1);
    const float wx = cx - static_cast<float>(x0);
    const float wy = cy - static_cast<float>(y0);

    const auto at = [&](int px, int py) {
        const std::size_t index =
            (static_cast<std::size_t>(py) * image.width + px) * image.channels + channel;
        return static_cast<float>(image.pixels[index]);
    };

    const float top = at(x0, y0) * (1.0f - wx) + at(x1, y0) * wx;
    const float bottom = at(x0, y1) * (1.0f - wx) + at(x1, y1) * wx;
    return top * (1.0f - wy) + bottom * wy;
}

}

// one inverse mapping, so the image is resampled only once
Image AugmentOnce(const Image& image, const AugmentSpec& spec, std::mt19937& rng) {
    if (image.Empty()) {
        return image;
    }

    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::uniform_int_distribution<int> coin(0, 1);

    const float angle = unit(rng) * spec.max_rotation_degrees * 3.14159265f / 180.0f;
    const float scale = 1.0f + unit(rng) * spec.max_scale;
    const float shift_x = unit(rng) * spec.max_shift * static_cast<float>(image.width);
    const float shift_y = unit(rng) * spec.max_shift * static_cast<float>(image.height);
    const bool flip = spec.flip_horizontal && coin(rng) == 1;

    const float centre_x = static_cast<float>(image.width - 1) * 0.5f;
    const float centre_y = static_cast<float>(image.height - 1) * 0.5f;
    const float cos_a = std::cos(angle);
    const float sin_a = std::sin(angle);
    const float inverse_scale = scale > 0.01f ? 1.0f / scale : 1.0f;

    Image out;
    out.width = image.width;
    out.height = image.height;
    out.channels = image.channels;
    out.pixels.resize(image.pixels.size());

    std::normal_distribution<float> grain(0.0f, spec.noise * 255.0f);

    for (int y = 0; y < out.height; ++y) {
        for (int x = 0; x < out.width; ++x) {
            float dx = static_cast<float>(x) - centre_x - shift_x;
            float dy = static_cast<float>(y) - centre_y - shift_y;

            if (flip) {
                dx = -dx;
            }

            const float source_x =
                centre_x + (dx * cos_a + dy * sin_a) * inverse_scale;
            const float source_y =
                centre_y + (-dx * sin_a + dy * cos_a) * inverse_scale;

            for (int c = 0; c < out.channels; ++c) {
                float value = SampleClamped(image, source_x, source_y, c);
                if (spec.noise > 0.0f) {
                    value += grain(rng);
                }

                const std::size_t index =
                    (static_cast<std::size_t>(y) * out.width + x) * out.channels + c;
                out.pixels[index] =
                    static_cast<std::uint8_t>(std::clamp(value, 0.0f, 255.0f));
            }
        }
    }

    return out;
}

}
