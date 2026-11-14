// An image in memory: 8-bit pixels, row by row.
#pragma once

#include <cstdint>
#include <vector>

namespace ic {
struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<std::uint8_t> pixels;

    bool Empty() const { return pixels.empty(); }
};

}
