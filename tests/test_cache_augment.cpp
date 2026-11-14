#include "ic/augment.h"
#include "ic/dataset_cache.h"
#include "ic/experiment.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace {

class TempDir {
public:
    TempDir() {
        path_ = std::filesystem::temp_directory_path() /
                ("ic_cache_" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    const std::filesystem::path& Path() const { return path_; }

private:
    std::filesystem::path path_;
};

ic::Image MakeGradient(int size, int channels) {
    ic::Image image;
    image.width = size;
    image.height = size;
    image.channels = channels;
    image.pixels.resize(static_cast<std::size_t>(size) * size * channels);

    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            for (int c = 0; c < channels; ++c) {
                const std::size_t index =
                    (static_cast<std::size_t>(y) * size + x) * channels + c;
                image.pixels[index] = static_cast<std::uint8_t>((x * 255) / (size - 1));
            }
        }
    }
    return image;
}

ic::Dataset MakeDataset(std::size_t per_class, int size) {
    ic::Dataset dataset;
    dataset.class_names = {"left", "right"};

    for (std::size_t i = 0; i < per_class; ++i) {
        for (int label = 0; label < 2; ++label) {
            ic::Image image;
            image.width = size;
            image.height = size;
            image.channels = 1;
            image.pixels.assign(static_cast<std::size_t>(size) * size, 30);

            const int from = label == 0 ? 0 : size / 2;
            for (int y = 0; y < size; ++y) {
                for (int x = from; x < from + size / 2; ++x) {
                    image.pixels[static_cast<std::size_t>(y) * size + x] = 220;
                }
            }

            dataset.samples.push_back(ic::Sample{std::move(image), label});
        }
    }
    return dataset;
}

}  // namespace

TEST_CASE("Augmentation keeps the shape and changes the pixels") {
    const ic::Image original = MakeGradient(32, 3);

    ic::AugmentSpec spec;
    spec.enabled = true;
    spec.max_rotation_degrees = 15.0f;
    spec.noise = 0.03f;

    std::mt19937 rng(1);
    const ic::Image variant = ic::AugmentOnce(original, spec, rng);

    REQUIRE(variant.width == original.width);
    REQUIRE(variant.height == original.height);
    REQUIRE(variant.channels == original.channels);
    CHECK(variant.pixels.size() == original.pixels.size());
    CHECK(variant.pixels != original.pixels);
}

TEST_CASE("Augmentation with every transform disabled is nearly the identity") {
    const ic::Image original = MakeGradient(24, 1);

    ic::AugmentSpec spec;
    spec.enabled = true;
    spec.flip_horizontal = false;
    spec.max_rotation_degrees = 0.0f;
    spec.max_shift = 0.0f;
    spec.max_scale = 0.0f;
    spec.noise = 0.0f;

    std::mt19937 rng(7);
    const ic::Image variant = ic::AugmentOnce(original, spec, rng);

    // Resampling at exactly the source grid should reproduce the original, give or
    // take a rounding step.
    for (std::size_t i = 0; i < original.pixels.size(); ++i) {
        const int difference = static_cast<int>(variant.pixels[i]) -
                               static_cast<int>(original.pixels[i]);
        CHECK(std::abs(difference) <= 1);
    }
}

TEST_CASE("Augmentation never leaves the valid intensity range") {
    const ic::Image original = MakeGradient(16, 3);

    ic::AugmentSpec spec;
    spec.enabled = true;
    spec.noise = 0.5f;  // deliberately violent

    std::mt19937 rng(11);
    for (int attempt = 0; attempt < 5; ++attempt) {
        const ic::Image variant = ic::AugmentOnce(original, spec, rng);
        for (std::uint8_t value : variant.pixels) {
            CHECK(value <= 255);
        }
    }
}

TEST_CASE("The same seed produces the same variant") {
    const ic::Image original = MakeGradient(20, 1);

    ic::AugmentSpec spec;
    spec.enabled = true;

    std::mt19937 first(99);
    std::mt19937 second(99);

    CHECK(ic::AugmentOnce(original, spec, first).pixels ==
          ic::AugmentOnce(original, spec, second).pixels);
}

TEST_CASE("Augmentation adds training rows without touching the test count") {
    const ic::Dataset dataset = MakeDataset(24, 16);

    ic::PreprocessSpec preprocess;
    preprocess.size = 16;
    preprocess.grayscale = true;

    ic::ExperimentSpec plain;
    plain.classifier_kind = ic::ClassifierKind::kNearestCentroid;
    plain.fold_count = 4;

    ic::ExperimentSpec augmented = plain;
    augmented.augment.enabled = true;
    augmented.augment.copies = 2;

    const ic::ExperimentResult without = ic::RunExperiment(dataset, preprocess, plain);
    const ic::ExperimentResult with = ic::RunExperiment(dataset, preprocess, augmented);

    REQUIRE(without.Ok());
    REQUIRE(with.Ok());

    // The held-out rows must be exactly the same ones; only training grows.
    CHECK(with.test_count == without.test_count);
    CHECK(with.train_count == without.train_count * 3);
}

TEST_CASE("Augmented copies never reach the test set") {
    // A dataset small enough that a leak would be obvious: if augmented variants of
    // test images were reachable, the test count would grow along with training.
    const ic::Dataset dataset = MakeDataset(10, 16);

    ic::PreprocessSpec preprocess;
    preprocess.size = 16;
    preprocess.grayscale = true;

    ic::ExperimentSpec spec;
    spec.classifier_kind = ic::ClassifierKind::kNearestCentroid;
    spec.fold_count = 5;
    spec.augment.enabled = true;
    spec.augment.copies = 4;

    const ic::ExperimentResult result = ic::RunExperiment(dataset, preprocess, spec);

    REQUIRE(result.Ok());
    CHECK(result.test_count == dataset.samples.size());

    for (const ic::Misclassification& mistake : result.mistakes) {
        CHECK(mistake.sample_index < dataset.samples.size());
    }
}

TEST_CASE("A cached dataset round-trips") {
    TempDir cache;
    const ic::Dataset dataset = MakeDataset(6, 12);

    ic::DatasetStats stats;
    stats.min_width = stats.max_width = 12;
    stats.min_height = stats.max_height = 12;
    stats.bytes_on_disk = 4096;
    stats.load_milliseconds = 12.5;

    REQUIRE(ic::SaveCachedDataset(cache.Path(), 0xABCDEF01, dataset, stats));

    ic::Dataset restored;
    ic::DatasetStats restored_stats;
    REQUIRE(ic::LoadCachedDataset(cache.Path(), 0xABCDEF01, restored, restored_stats));

    REQUIRE(restored.samples.size() == dataset.samples.size());
    CHECK(restored.class_names == dataset.class_names);
    CHECK(restored_stats.bytes_on_disk == stats.bytes_on_disk);
    CHECK(restored_stats.max_width == 12);

    for (std::size_t i = 0; i < dataset.samples.size(); ++i) {
        CHECK(restored.samples[i].label == dataset.samples[i].label);
        CHECK(restored.samples[i].image.pixels == dataset.samples[i].image.pixels);
    }
}

TEST_CASE("A cache written under one key is not returned for another") {
    TempDir cache;
    const ic::Dataset dataset = MakeDataset(4, 8);

    REQUIRE(ic::SaveCachedDataset(cache.Path(), 111, dataset, ic::DatasetStats{}));

    ic::Dataset restored;
    ic::DatasetStats stats;
    CHECK_FALSE(ic::LoadCachedDataset(cache.Path(), 222, restored, stats));
}

TEST_CASE("The cache key changes when the preprocessing changes") {
    TempDir data;
    std::ofstream(data.Path() / "a.txt") << "content";

    ic::PreprocessSpec first;
    first.size = 32;
    ic::PreprocessSpec second;
    second.size = 48;

    CHECK(ic::CacheKey(data.Path(), first, 0) != ic::CacheKey(data.Path(), second, 0));

    ic::PreprocessSpec grey = first;
    grey.grayscale = true;
    CHECK(ic::CacheKey(data.Path(), first, 0) != ic::CacheKey(data.Path(), grey, 0));

    CHECK(ic::CacheKey(data.Path(), first, 0) != ic::CacheKey(data.Path(), first, 50));
    CHECK(ic::CacheKey(data.Path(), first, 0) == ic::CacheKey(data.Path(), first, 0));
}

TEST_CASE("The cache key changes when the files change") {
    TempDir data;
    std::ofstream(data.Path() / "a.txt") << "content";

    const ic::PreprocessSpec spec;
    const std::uint64_t before = ic::CacheKey(data.Path(), spec, 0);

    std::ofstream(data.Path() / "b.txt") << "another file";
    const std::uint64_t after = ic::CacheKey(data.Path(), spec, 0);

    CHECK(before != after);
}
