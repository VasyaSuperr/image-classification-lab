#include "ic/preprocess.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

namespace {

ic::Image MakeGray(int width, int height, std::vector<std::uint8_t> values) {
    ic::Image image;
    image.width = width;
    image.height = height;
    image.channels = 1;
    image.pixels = std::move(values);
    return image;
}

}  // namespace

TEST_CASE("Resizing a uniform image keeps every value") {
    const ic::Image image = MakeGray(4, 4, std::vector<std::uint8_t>(16, 77));

    const ic::Image resized = ic::Resize(image, 2, 2);

    REQUIRE(resized.width == 2);
    REQUIRE(resized.height == 2);
    CHECK(resized.pixels == std::vector<std::uint8_t>{77, 77, 77, 77});
}

TEST_CASE("Resizing to the same size is a no-op") {
    const ic::Image image = MakeGray(2, 2, {10, 20, 30, 40});

    const ic::Image resized = ic::Resize(image, 2, 2);

    CHECK(resized.pixels == image.pixels);
}

TEST_CASE("Downscaling averages rather than dropping pixels") {
    const ic::Image image = MakeGray(2, 2, {0, 100, 100, 200});

    const ic::Image resized = ic::Resize(image, 1, 1);

    REQUIRE(resized.pixels.size() == 1);
    CHECK(resized.pixels[0] == 100);
}

TEST_CASE("Upscaling preserves the corner values") {
    const ic::Image image = MakeGray(2, 2, {0, 60, 120, 180});

    const ic::Image resized = ic::Resize(image, 4, 4);

    REQUIRE(resized.width == 4);
    CHECK(resized.pixels.front() == 0);
    CHECK(resized.pixels.back() == 180);
}

TEST_CASE("Resizing rejects empty input and non-positive sizes") {
    CHECK(ic::Resize(ic::Image{}, 4, 4).Empty());
    CHECK(ic::Resize(MakeGray(2, 2, {1, 2, 3, 4}), 0, 4).Empty());
}

TEST_CASE("Greyscale collapses colour to one channel") {
    ic::Image image;
    image.width = 2;
    image.height = 1;
    image.channels = 3;
    image.pixels = {255, 255, 255, 0, 0, 0};

    const ic::Image grey = ic::ToGrayscale(image);

    REQUIRE(grey.channels == 1);
    CHECK(grey.pixels == std::vector<std::uint8_t>{255, 0});
}

TEST_CASE("Greyscale leaves an already grey image untouched") {
    const ic::Image image = MakeGray(2, 1, {5, 9});

    CHECK(ic::ToGrayscale(image).pixels == image.pixels);
}

TEST_CASE("Histogram equalisation stretches a narrow range to the full span") {
    const ic::Image image = MakeGray(2, 2, {100, 101, 102, 103});

    const ic::Image equalized = ic::EqualizeHistogram(image);

    CHECK(equalized.pixels == std::vector<std::uint8_t>{0, 85, 170, 255});
}

TEST_CASE("Histogram equalisation keeps a black background black") {
    // A digit: mostly black, a few bright pixels. The background must stay at 0.
    const ic::Image image = MakeGray(4, 2, {0, 0, 0, 0, 0, 0, 120, 200});

    const ic::Image equalized = ic::EqualizeHistogram(image);

    CHECK(equalized.pixels.front() == 0);
    CHECK(equalized.pixels.back() == 255);
}

TEST_CASE("Histogram equalisation leaves a flat image as it is") {
    const ic::Image image = MakeGray(2, 2, {77, 77, 77, 77});

    CHECK(ic::EqualizeHistogram(image).pixels == image.pixels);
}

TEST_CASE("Shifting moves the picture and fills the gap with the background") {
    const ic::Image image = MakeGray(3, 2, {5, 0, 9,
                                            5, 7, 0});

    CHECK(ic::Shift(image, 1, 0).pixels == std::vector<std::uint8_t>{5, 5, 0,
                                                                     5, 5, 7});
    CHECK(ic::Shift(image, 0, -1).pixels == std::vector<std::uint8_t>{5, 7, 0,
                                                                      5, 5, 5});
    CHECK(ic::Shift(image, 0, 0).pixels == image.pixels);
    CHECK(ic::Shift(image, 5, 0).pixels == std::vector<std::uint8_t>(6, 5));
}
