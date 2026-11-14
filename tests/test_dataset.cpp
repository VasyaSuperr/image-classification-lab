#include "ic/dataset.h"

#include <catch2/catch_test_macros.hpp>

// The implementation lives in test_image_io.cpp; this file only needs the declarations.
#include "stb_image_write.h"

#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

class TempTree {
public:
    TempTree() {
        root_ = std::filesystem::temp_directory_path() /
                ("ic_dataset_" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(root_);
    }

    ~TempTree() {
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }

    const std::filesystem::path& Root() const { return root_; }

    void WriteImage(const std::string& class_name, const std::string& file, int width,
                    int height, std::uint8_t value) {
        const std::filesystem::path dir = root_ / class_name;
        std::filesystem::create_directories(dir);

        const std::vector<std::uint8_t> pixels(
            static_cast<std::size_t>(width) * height * 3, value);
        stbi_write_png((dir / file).string().c_str(), width, height, 3, pixels.data(),
                       width * 3);
    }

    void WriteGarbage(const std::string& class_name, const std::string& file) {
        const std::filesystem::path dir = root_ / class_name;
        std::filesystem::create_directories(dir);
        std::ofstream(dir / file) << "not an image";
    }

private:
    std::filesystem::path root_;
};

}  // namespace

TEST_CASE("Directory names become class labels in sorted order") {
    TempTree tree;
    tree.WriteImage("zebra", "a.png", 8, 8, 10);
    tree.WriteImage("apple", "a.png", 8, 8, 20);

    const ic::DatasetLoadResult result =
        ic::LoadDatasetFromDirectory(tree.Root(), ic::PreprocessSpec{});

    REQUIRE(result.Ok());
    REQUIRE(result.dataset.class_names.size() == 2);
    CHECK(result.dataset.class_names[0] == "apple");
    CHECK(result.dataset.class_names[1] == "zebra");
}

TEST_CASE("Every sample is preprocessed to the requested shape") {
    TempTree tree;
    tree.WriteImage("a", "one.png", 20, 12, 128);
    tree.WriteImage("a", "two.png", 5, 40, 64);

    ic::PreprocessSpec spec;
    spec.size = 16;
    spec.grayscale = true;

    const ic::DatasetLoadResult result = ic::LoadDatasetFromDirectory(tree.Root(), spec);

    REQUIRE(result.Ok());
    REQUIRE(result.dataset.samples.size() == 2);
    for (const ic::Sample& sample : result.dataset.samples) {
        CHECK(sample.image.width == 16);
        CHECK(sample.image.height == 16);
        CHECK(sample.image.channels == 1);
        CHECK(sample.image.pixels.size() == 256);
    }
}

TEST_CASE("Unreadable files are skipped rather than failing the whole load") {
    TempTree tree;
    tree.WriteImage("a", "good.png", 8, 8, 200);
    tree.WriteGarbage("a", "broken.png");

    const ic::DatasetLoadResult result =
        ic::LoadDatasetFromDirectory(tree.Root(), ic::PreprocessSpec{});

    REQUIRE(result.Ok());
    CHECK(result.dataset.samples.size() == 1);
    CHECK(result.skipped.size() == 1);
}

TEST_CASE("Counts per class are reported") {
    TempTree tree;
    tree.WriteImage("a", "1.png", 8, 8, 10);
    tree.WriteImage("a", "2.png", 8, 8, 20);
    tree.WriteImage("b", "1.png", 8, 8, 30);

    const ic::DatasetLoadResult result =
        ic::LoadDatasetFromDirectory(tree.Root(), ic::PreprocessSpec{});

    REQUIRE(result.Ok());
    const std::vector<std::size_t> counts = result.dataset.CountsPerClass();
    REQUIRE(counts.size() == 2);
    CHECK(counts[0] == 2);
    CHECK(counts[1] == 1);
}

TEST_CASE("A directory without class subdirectories reports an error") {
    TempTree tree;

    const ic::DatasetLoadResult result =
        ic::LoadDatasetFromDirectory(tree.Root(), ic::PreprocessSpec{});

    CHECK_FALSE(result.Ok());
}

TEST_CASE("A path that is not a directory reports an error") {
    const ic::DatasetLoadResult result = ic::LoadDatasetFromDirectory(
        std::filesystem::temp_directory_path() / "ic_definitely_missing_dir",
        ic::PreprocessSpec{});

    CHECK_FALSE(result.Ok());
}
