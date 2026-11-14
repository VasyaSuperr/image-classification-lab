#include "ic/visualise.h"

#include <catch2/catch_test_macros.hpp>

#include <vector>

TEST_CASE("Heat map keeps its colour when a few weights are outliers", "[visualise]") {
    // A 10x10 map with ordinary weights of +/-1 and one huge weight in the corner,
    // the shape standardised linear models produce for a pixel that barely varies.
    std::vector<float> weights(100);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = (i % 2 == 0) ? 1.0f : -1.0f;
    }
    weights[0] = 1000.0f;

    const ic::Image map = ic::WeightsToHeatmap(weights, 10, 1);
    REQUIRE(map.width == 10);
    REQUIRE(map.channels == 3);

    // Pixel 2 is an ordinary positive weight: it must read clearly red, not grey.
    const std::uint8_t* positive = map.pixels.data() + 2 * 3;
    REQUIRE(positive[0] > 200);
    REQUIRE(positive[2] < 80);

    // Pixel 1 is an ordinary negative weight: clearly blue.
    const std::uint8_t* negative = map.pixels.data() + 1 * 3;
    REQUIRE(negative[2] > 200);
    REQUIRE(negative[0] < 80);

    // The outlier saturates instead of wrapping around.
    const std::uint8_t* outlier = map.pixels.data();
    REQUIRE(outlier[0] >= positive[0]);
}

TEST_CASE("Heat map of all-zero weights is neutral grey", "[visualise]") {
    const ic::Image map = ic::WeightsToHeatmap(std::vector<float>(16, 0.0f), 4, 1);
    for (std::uint8_t value : map.pixels) {
        REQUIRE(value == 128);
    }
}

TEST_CASE("Pixel spread is zero where every image agrees", "[visualise]") {
    // Two 2x1 greyscale images: the first pixel is black in both, the second flips
    // between black and white, so only the second has any spread.
    ic::Dataset dataset;
    dataset.class_names = {"a"};
    for (std::uint8_t value : {std::uint8_t{0}, std::uint8_t{255}}) {
        ic::Sample sample;
        sample.image.width = 2;
        sample.image.height = 1;
        sample.image.channels = 1;
        sample.image.pixels = {0, value};
        dataset.samples.push_back(sample);
    }

    const std::vector<float> spread = ic::PixelSpread(dataset);
    REQUIRE(spread.size() == 2);
    REQUIRE(spread[0] == 0.0f);
    REQUIRE(spread[1] > 0.49f);
    REQUIRE(spread[1] < 0.51f);
}
