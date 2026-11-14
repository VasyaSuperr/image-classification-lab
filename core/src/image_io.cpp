// Image files are decoded by stb_image.
#include "ic/image_io.h"

#include "stb_image.h"

#include <fstream>
#include <iterator>

namespace ic {
LoadResult LoadImage(const std::filesystem::path& path) {
    LoadResult result;

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        result.error = "cannot open file";
        return result;
    }

    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)),
                                  std::istreambuf_iterator<char>());
    if (bytes.empty()) {
        result.error = "file is empty";
        return result;
    }

    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc* decoded = stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(bytes.data()),
                                             static_cast<int>(bytes.size()), &width, &height,
                                             &channels, 0);
    if (decoded == nullptr) {
        result.error = stbi_failure_reason();
        return result;
    }

    const std::size_t count = static_cast<std::size_t>(width) * height * channels;
    result.image.width = width;
    result.image.height = height;
    result.image.channels = channels;
    result.image.pixels.assign(decoded, decoded + count);
    stbi_image_free(decoded);

    return result;
}

}
