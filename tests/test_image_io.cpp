#include "ic/image_io.h"

#include <catch2/catch_test_macros.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

std::filesystem::path MakeTempPath(const std::string& name) {
    return std::filesystem::temp_directory_path() / name;
}

}  // namespace

TEST_CASE("Loading a written PNG round-trips size and pixels") {
    const std::filesystem::path path = MakeTempPath("ic_test_rgb.png");

    const int width = 2;
    const int height = 2;
    const std::vector<std::uint8_t> written = {
        255, 0,   0,    // red
        0,   255, 0,    // green
        0,   0,   255,  // blue
        255, 255, 255,  // white
    };
    REQUIRE(stbi_write_png(path.string().c_str(), width, height, 3, written.data(), width * 3) != 0);

    const ic::LoadResult result = ic::LoadImage(path);

    REQUIRE(result.Ok());
    CHECK(result.image.width == width);
    CHECK(result.image.height == height);
    CHECK(result.image.channels == 3);
    CHECK(result.image.pixels == written);

    std::filesystem::remove(path);
}

TEST_CASE("Loading a missing file reports an error instead of throwing") {
    const ic::LoadResult result = ic::LoadImage(MakeTempPath("ic_no_such_file.png"));

    CHECK_FALSE(result.Ok());
    CHECK(result.image.Empty());
}

TEST_CASE("Loading a file that is not an image reports an error") {
    const std::filesystem::path path = MakeTempPath("ic_test_garbage.png");
    {
        std::ofstream file(path, std::ios::binary);
        file << "this is plainly not an image";
    }

    const ic::LoadResult result = ic::LoadImage(path);

    CHECK_FALSE(result.Ok());
    CHECK(result.image.Empty());

    std::filesystem::remove(path);
}
