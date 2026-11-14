// Random variants of a training image.
#pragma once

#include "ic/image.h"

#include <cstdint>
#include <random>

namespace ic {
// what may change and by how much
struct AugmentSpec {
    bool enabled = false;
    int copies = 1;
    bool flip_horizontal = true;
    float max_rotation_degrees = 12.0f;
    float max_shift = 0.08f;
    float max_scale = 0.10f;
    float noise = 0.04f;
    std::uint32_t seed = 1;
};

// one flipped, rotated, shifted, scaled and noised copy
Image AugmentOnce(const Image& image, const AugmentSpec& spec, std::mt19937& rng);

}
