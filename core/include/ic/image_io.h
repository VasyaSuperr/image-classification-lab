// Reading an image file.
#pragma once

#include "ic/image.h"

#include <filesystem>
#include <string>

namespace ic {
struct LoadResult {
    Image image;
    std::string error;

    bool Ok() const { return error.empty(); }
};

LoadResult LoadImage(const std::filesystem::path& path);

}
