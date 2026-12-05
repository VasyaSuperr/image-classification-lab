#include "ic/features.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

ic::Image MakeImage(int size, int channels, std::uint8_t value) {
    ic::Image image;
    image.width = size;
    image.height = size;
    image.channels = channels;
    image.pixels.assign(static_cast<std::size_t>(size) * size * channels, value);
    return image;
}

ic::PreprocessSpec SpecFor(int size, bool grayscale) {
    ic::PreprocessSpec spec;
    spec.size = size;
    spec.grayscale = grayscale;
    return spec;
}

}  // namespace

TEST_CASE("Raw pixel features are scaled into zero to one") {
    const ic::PreprocessSpec spec = SpecFor(4, true);
    const auto extractor = ic::MakeExtractor(ic::FeatureKind::kRawPixels, spec);

    const std::vector<float> features = extractor->Transform(MakeImage(4, 1, 255));

    REQUIRE(features.size() == 16);
    for (float value : features) {
        CHECK(value == Catch::Approx(1.0f));
    }
}

TEST_CASE("Raw pixel output size matches the preprocessing spec") {
    CHECK(ic::MakeExtractor(ic::FeatureKind::kRawPixels, SpecFor(32, false))->OutputSize() ==
          32 * 32 * 3);
    CHECK(ic::MakeExtractor(ic::FeatureKind::kRawPixels, SpecFor(16, true))->OutputSize() ==
          16 * 16);
}

TEST_CASE("HOG of a flat image has no gradient energy") {
    const auto extractor = ic::MakeExtractor(ic::FeatureKind::kHog, SpecFor(32, true));

    const std::vector<float> features = extractor->Transform(MakeImage(32, 1, 128));

    REQUIRE(features.size() == extractor->OutputSize());
    for (float value : features) {
        CHECK(value == Catch::Approx(0.0f).margin(1e-5f));
    }
}

TEST_CASE("HOG responds to an edge") {
    ic::Image image = MakeImage(32, 1, 0);
    for (int y = 0; y < 32; ++y) {
        for (int x = 16; x < 32; ++x) {
            image.pixels[static_cast<std::size_t>(y) * 32 + x] = 255;
        }
    }

    const auto extractor = ic::MakeExtractor(ic::FeatureKind::kHog, SpecFor(32, true));
    const std::vector<float> features = extractor->Transform(image);

    float total = 0.0f;
    for (float value : features) {
        total += value;
    }
    CHECK(total > 0.1f);
}

TEST_CASE("HOG output size is stable for a given spec") {
    const auto extractor = ic::MakeExtractor(ic::FeatureKind::kHog, SpecFor(32, true));

    CHECK(extractor->Transform(MakeImage(32, 1, 40)).size() == extractor->OutputSize());
    CHECK(extractor->Transform(MakeImage(32, 1, 200)).size() == extractor->OutputSize());
}

TEST_CASE("Colour histogram sums to one per channel") {
    const auto extractor =
        ic::MakeExtractor(ic::FeatureKind::kColorHistogram, SpecFor(8, false));

    const std::vector<float> features = extractor->Transform(MakeImage(8, 3, 100));

    REQUIRE(features.size() == extractor->OutputSize());

    const std::size_t bins = features.size() / 3;
    for (std::size_t channel = 0; channel < 3; ++channel) {
        float sum = 0.0f;
        for (std::size_t bin = 0; bin < bins; ++bin) {
            sum += features[channel * bins + bin];
        }
        CHECK(sum == Catch::Approx(1.0f));
    }
}

TEST_CASE("Colour histogram puts uniform images in a single bin") {
    const auto extractor =
        ic::MakeExtractor(ic::FeatureKind::kColorHistogram, SpecFor(8, false));

    const std::vector<float> features = extractor->Transform(MakeImage(8, 3, 0));

    CHECK(features[0] == Catch::Approx(1.0f));
    CHECK(features[1] == Catch::Approx(0.0f));
}

TEST_CASE("Extracting a dataset produces one row per sample with matching labels") {
    ic::Dataset dataset;
    dataset.class_names = {"a", "b"};
    dataset.samples.push_back(ic::Sample{MakeImage(8, 1, 10), 0});
    dataset.samples.push_back(ic::Sample{MakeImage(8, 1, 250), 1});

    const auto extractor = ic::MakeExtractor(ic::FeatureKind::kRawPixels, SpecFor(8, true));
    const ic::FeatureMatrix matrix = ic::ExtractAll(dataset, *extractor);

    REQUIRE(matrix.rows == 2);
    REQUIRE(matrix.columns == 64);
    CHECK(matrix.labels == std::vector<int>{0, 1});
    CHECK(matrix.Row(0)[0] < matrix.Row(1)[0]);
}

TEST_CASE("HOG output size follows the cell size") {
    CHECK(ic::MakeExtractor(ic::FeatureKind::kHog, SpecFor(28, true))->OutputSize() == 144);
    CHECK(ic::MakeExtractor(ic::FeatureKind::kHog, SpecFor(32, true))->OutputSize() == 324);
    CHECK(ic::MakeExtractor(ic::FeatureKind::kHog, SpecFor(28, true), 4)->OutputSize() == 1296);
    CHECK(ic::MakeExtractor(ic::FeatureKind::kHog, SpecFor(32, true), 4)->OutputSize() == 1764);
}

TEST_CASE("HOG keeps the pixels left over when the size does not divide by the cell") {
    // 28 = 3 * 8 + 4: an edge in the last four columns must still count.
    ic::Image image = MakeImage(28, 1, 0);
    for (int y = 0; y < 28; ++y) {
        for (int x = 26; x < 28; ++x) {
            image.pixels[static_cast<std::size_t>(y) * 28 + x] = 255;
        }
    }
    const std::vector<float> cells = ic::HogCellHistograms(image, 3, 3);
    float last_column = 0.0f;
    for (int cy = 0; cy < 3; ++cy) {
        for (int b = 0; b < ic::kHogBins; ++b) {
            last_column += cells[(static_cast<std::size_t>(cy) * 3 + 2) * ic::kHogBins + b];
        }
    }
    CHECK(last_column > 0.0f);
}
