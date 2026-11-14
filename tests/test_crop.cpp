#include "ic/crop.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

namespace {

// Single channel image, values given row by row.
ic::Image MakeGray(int width, int height, std::vector<std::uint8_t> values) {
    ic::Image image;
    image.width = width;
    image.height = height;
    image.channels = 1;
    image.pixels = std::move(values);
    return image;
}

}  // namespace

TEST_CASE("Object bounds find a bright block on a dark background") {
    const ic::Image image = MakeGray(5, 4, {
        0,   0,   0,   0, 0,
        0, 200, 200,   0, 0,
        0, 200, 200,   0, 0,
        0,   0,   0,   0, 0,
    });

    const ic::Rect bounds = ic::AutoCropBounds(image, ic::AutoCropMode::kObjectBounds, 40);

    CHECK(bounds.x == 1);
    CHECK(bounds.y == 1);
    CHECK(bounds.width == 2);
    CHECK(bounds.height == 2);
}

TEST_CASE("Object bounds also work when the object is darker than the background") {
    const ic::Image image = MakeGray(4, 3, {
        255, 255, 255, 255,
        255,   0,   0, 255,
        255, 255, 255, 255,
    });

    const ic::Rect bounds = ic::AutoCropBounds(image, ic::AutoCropMode::kObjectBounds, 40);

    CHECK(bounds.x == 1);
    CHECK(bounds.y == 1);
    CHECK(bounds.width == 2);
    CHECK(bounds.height == 1);
}

TEST_CASE("Isolated noise specks do not stretch the object bounds") {
    // The block is 2x2 in the middle; the three lone bright pixels near the edges are
    // noise and must not pull the box out to them.
    const ic::Image image = MakeGray(7, 6, {
        0,   0,   0,   0,   0,   0, 200,
        0,   0,   0,   0,   0,   0,   0,
        0,   0, 200, 200,   0,   0,   0,
        0,   0, 200, 200,   0,   0,   0,
        0,   0,   0,   0,   0,   0,   0,
      200,   0,   0,   0,   0, 200,   0,
    });

    const ic::Rect bounds = ic::AutoCropBounds(image, ic::AutoCropMode::kObjectBounds, 40);

    CHECK(bounds.x == 2);
    CHECK(bounds.y == 2);
    CHECK(bounds.width == 2);
    CHECK(bounds.height == 2);
}

TEST_CASE("A one-pixel-wide line keeps its full length") {
    const ic::Image image = MakeGray(6, 3, {
        0,   0,   0,   0,   0, 0,
        0, 200, 200, 200, 200, 0,
        0,   0,   0,   0,   0, 0,
    });

    const ic::Rect bounds = ic::AutoCropBounds(image, ic::AutoCropMode::kObjectBounds, 40);

    CHECK(bounds.x == 1);
    CHECK(bounds.width == 4);
    CHECK(bounds.height == 1);
}

TEST_CASE("A uniform image yields the whole frame rather than an empty rectangle") {
    const ic::Image image = MakeGray(3, 2, {10, 10, 10, 10, 10, 10});

    const ic::Rect bounds = ic::AutoCropBounds(image, ic::AutoCropMode::kObjectBounds, 40);

    CHECK(bounds.x == 0);
    CHECK(bounds.y == 0);
    CHECK(bounds.width == 3);
    CHECK(bounds.height == 2);
}

TEST_CASE("Centre square takes the middle of the longer side") {
    const ic::Image image = MakeGray(9, 5, std::vector<std::uint8_t>(45, 0));

    const ic::Rect bounds = ic::AutoCropBounds(image, ic::AutoCropMode::kCenterSquare, 0);

    CHECK(bounds.x == 2);
    CHECK(bounds.y == 0);
    CHECK(bounds.width == 5);
    CHECK(bounds.height == 5);
}

TEST_CASE("Cropping copies the requested pixels") {
    const ic::Image image = MakeGray(3, 3, {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
    });

    const ic::Image cropped = ic::Crop(image, ic::Rect{1, 1, 2, 2});

    REQUIRE(cropped.width == 2);
    REQUIRE(cropped.height == 2);
    CHECK(cropped.pixels == std::vector<std::uint8_t>{5, 6, 8, 9});
}

TEST_CASE("Cropping clamps a rectangle that runs past the edge") {
    const ic::Image image = MakeGray(3, 3, {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
    });

    const ic::Image cropped = ic::Crop(image, ic::Rect{2, 2, 10, 10});

    REQUIRE(cropped.width == 1);
    REQUIRE(cropped.height == 1);
    CHECK(cropped.pixels == std::vector<std::uint8_t>{9});
}

TEST_CASE("Cropping fully outside the image yields an empty image") {
    const ic::Image image = MakeGray(2, 2, {1, 2, 3, 4});

    CHECK(ic::Crop(image, ic::Rect{5, 5, 2, 2}).Empty());
    CHECK(ic::Crop(image, ic::Rect{0, 0, 0, 0}).Empty());
}

TEST_CASE("Cropping preserves colour channels") {
    ic::Image image;
    image.width = 2;
    image.height = 1;
    image.channels = 3;
    image.pixels = {10, 20, 30, 40, 50, 60};

    const ic::Image cropped = ic::Crop(image, ic::Rect{1, 0, 1, 1});

    REQUIRE(cropped.channels == 3);
    CHECK(cropped.pixels == std::vector<std::uint8_t>{40, 50, 60});
}
