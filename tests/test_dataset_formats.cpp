#include "ic/dataset_formats.h"

#include <catch2/catch_test_macros.hpp>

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
                ("ic_formats_" + std::to_string(std::random_device{}()));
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

void WriteBytes(const std::filesystem::path& path, const std::vector<unsigned char>& bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
}

void AppendBigEndian32(std::vector<unsigned char>& bytes, std::uint32_t value) {
    bytes.push_back(static_cast<unsigned char>((value >> 24) & 0xFF));
    bytes.push_back(static_cast<unsigned char>((value >> 16) & 0xFF));
    bytes.push_back(static_cast<unsigned char>((value >> 8) & 0xFF));
    bytes.push_back(static_cast<unsigned char>(value & 0xFF));
}

// Builds a real pair of idx files: images where every pixel carries the label, so a
// wrong stride or a byte-order mistake shows up as a wrong label rather than noise.
void WriteMnist(const std::filesystem::path& directory, std::size_t count, int side) {
    std::vector<unsigned char> images;
    images.reserve(16 + count * static_cast<std::size_t>(side) * side);
    AppendBigEndian32(images, 2051);
    AppendBigEndian32(images, static_cast<std::uint32_t>(count));
    AppendBigEndian32(images, static_cast<std::uint32_t>(side));
    AppendBigEndian32(images, static_cast<std::uint32_t>(side));

    std::vector<unsigned char> labels;
    AppendBigEndian32(labels, 2049);
    AppendBigEndian32(labels, static_cast<std::uint32_t>(count));

    for (std::size_t i = 0; i < count; ++i) {
        const unsigned char label = static_cast<unsigned char>(i % 10);
        labels.push_back(label);
        images.insert(images.end(), static_cast<std::size_t>(side) * side,
                      static_cast<unsigned char>(label * 25));
    }

    WriteBytes(directory / "train-images-idx3-ubyte", images);
    WriteBytes(directory / "train-labels-idx1-ubyte", labels);
}

// One CIFAR batch with the planes deliberately different, so interleaving mistakes
// are visible as swapped colours rather than merely suspected.
void WriteCifar(const std::filesystem::path& directory, std::size_t count) {
    constexpr std::size_t kPlane = 32 * 32;
    std::vector<unsigned char> bytes;
    bytes.reserve(count * (1 + kPlane * 3));

    for (std::size_t i = 0; i < count; ++i) {
        bytes.push_back(static_cast<unsigned char>(i % 10));
        bytes.insert(bytes.end(), kPlane, 200);  // red plane
        bytes.insert(bytes.end(), kPlane, 100);  // green plane
        bytes.insert(bytes.end(), kPlane, 50);   // blue plane
    }

    WriteBytes(directory / "data_batch_1.bin", bytes);
}

}  // namespace

TEST_CASE("A folder of idx files is detected as MNIST") {
    TempDir dir;
    WriteMnist(dir.Path(), 20, 28);

    CHECK(ic::DetectFormat(dir.Path()) == ic::DatasetFormat::kMnist);
}

TEST_CASE("A folder of CIFAR batches is detected as CIFAR-10") {
    TempDir dir;
    WriteCifar(dir.Path(), 5);

    CHECK(ic::DetectFormat(dir.Path()) == ic::DatasetFormat::kCifar10);
}

TEST_CASE("A folder of subdirectories is detected as the folder layout") {
    TempDir dir;
    std::filesystem::create_directories(dir.Path() / "cats");
    std::filesystem::create_directories(dir.Path() / "dogs");

    CHECK(ic::DetectFormat(dir.Path()) == ic::DatasetFormat::kFolders);
}

TEST_CASE("An empty folder is not mistaken for a dataset") {
    TempDir dir;

    CHECK(ic::DetectFormat(dir.Path()) == ic::DatasetFormat::kUnknown);
    CHECK_FALSE(ic::LoadAnyDataset(dir.Path(), ic::PreprocessSpec{}).Ok());
}

TEST_CASE("MNIST loads with ten classes and the labels the file gives") {
    TempDir dir;
    WriteMnist(dir.Path(), 30, 28);

    ic::PreprocessSpec spec;
    spec.size = 16;
    spec.grayscale = true;

    const ic::DatasetLoadResult result = ic::LoadMnist(dir.Path(), spec);

    REQUIRE(result.Ok());
    CHECK(result.dataset.ClassCount() == 10);
    CHECK(result.dataset.samples.size() == 30);
    CHECK(result.dataset.class_names[0] == "0");
    CHECK(result.dataset.class_names[9] == "9");

    for (std::size_t i = 0; i < result.dataset.samples.size(); ++i) {
        CHECK(result.dataset.samples[i].label == static_cast<int>(i % 10));
        CHECK(result.dataset.samples[i].image.width == 16);
        CHECK(result.dataset.samples[i].image.channels == 1);
    }

    CHECK(result.stats.max_width == 28);
    CHECK(result.stats.max_height == 28);
}

TEST_CASE("MNIST rejects a file whose magic number is wrong") {
    TempDir dir;
    std::vector<unsigned char> broken;
    AppendBigEndian32(broken, 1234);
    AppendBigEndian32(broken, 1);
    AppendBigEndian32(broken, 4);
    AppendBigEndian32(broken, 4);
    broken.insert(broken.end(), 16, 0);
    WriteBytes(dir.Path() / "train-images-idx3-ubyte", broken);

    std::vector<unsigned char> labels;
    AppendBigEndian32(labels, 2049);
    AppendBigEndian32(labels, 1);
    labels.push_back(0);
    WriteBytes(dir.Path() / "train-labels-idx1-ubyte", labels);

    const ic::DatasetLoadResult result = ic::LoadMnist(dir.Path(), ic::PreprocessSpec{});

    CHECK_FALSE(result.Ok());
}

TEST_CASE("MNIST rejects a truncated file rather than reading past the end") {
    TempDir dir;
    std::vector<unsigned char> images;
    AppendBigEndian32(images, 2051);
    AppendBigEndian32(images, 100);  // claims 100 images
    AppendBigEndian32(images, 28);
    AppendBigEndian32(images, 28);
    images.insert(images.end(), 28 * 28, 0);  // but holds one
    WriteBytes(dir.Path() / "train-images-idx3-ubyte", images);

    std::vector<unsigned char> labels;
    AppendBigEndian32(labels, 2049);
    AppendBigEndian32(labels, 100);
    labels.insert(labels.end(), 100, 0);
    WriteBytes(dir.Path() / "train-labels-idx1-ubyte", labels);

    CHECK_FALSE(ic::LoadMnist(dir.Path(), ic::PreprocessSpec{}).Ok());
}

TEST_CASE("CIFAR-10 loads with its planes interleaved into pixels") {
    TempDir dir;
    WriteCifar(dir.Path(), 20);

    ic::PreprocessSpec spec;
    spec.size = 32;
    spec.grayscale = false;

    const ic::DatasetLoadResult result = ic::LoadCifar10(dir.Path(), spec);

    REQUIRE(result.Ok());
    CHECK(result.dataset.ClassCount() == 10);
    CHECK(result.dataset.samples.size() == 20);
    CHECK(result.dataset.class_names[0] == "airplane");

    const ic::Image& image = result.dataset.samples.front().image;
    REQUIRE(image.channels == 3);
    REQUIRE(image.pixels.size() >= 3);

    // Red 200, green 100, blue 50 as written; anything else means the planes were
    // copied straight through instead of being interleaved.
    CHECK(image.pixels[0] == 200);
    CHECK(image.pixels[1] == 100);
    CHECK(image.pixels[2] == 50);
}

TEST_CASE("CIFAR-10 reads class names from batches.meta when present") {
    TempDir dir;
    WriteCifar(dir.Path(), 10);

    std::ofstream meta(dir.Path() / "batches.meta.txt");
    for (int i = 0; i < 10; ++i) {
        meta << "class" << i << "\n";
    }
    meta.close();

    const ic::DatasetLoadResult result = ic::LoadCifar10(dir.Path(), ic::PreprocessSpec{});

    REQUIRE(result.Ok());
    CHECK(result.dataset.class_names[0] == "class0");
    CHECK(result.dataset.class_names[9] == "class9");
}

TEST_CASE("The per-class limit keeps the classes balanced") {
    TempDir dir;
    WriteMnist(dir.Path(), 100, 28);

    const ic::DatasetLoadResult result = ic::LoadMnist(dir.Path(), ic::PreprocessSpec{}, 3);

    REQUIRE(result.Ok());
    CHECK(result.dataset.samples.size() == 30);

    const std::vector<std::size_t> counts = result.dataset.CountsPerClass();
    for (std::size_t count : counts) {
        CHECK(count == 3);
    }
}

TEST_CASE("Dispatching by detected format reaches the right loader") {
    TempDir mnist;
    WriteMnist(mnist.Path(), 10, 28);
    const ic::DatasetLoadResult from_mnist =
        ic::LoadAnyDataset(mnist.Path(), ic::PreprocessSpec{});
    REQUIRE(from_mnist.Ok());
    CHECK(from_mnist.dataset.class_names[3] == "3");

    TempDir cifar;
    WriteCifar(cifar.Path(), 10);
    const ic::DatasetLoadResult from_cifar =
        ic::LoadAnyDataset(cifar.Path(), ic::PreprocessSpec{});
    REQUIRE(from_cifar.Ok());
    CHECK(from_cifar.dataset.class_names[0] == "airplane");
}
