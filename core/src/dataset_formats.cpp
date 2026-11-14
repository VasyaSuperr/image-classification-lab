// MNIST idx and CIFAR-10 binary files, plain or gzipped.
#include "ic/dataset_formats.h"

#include "stb_image.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

namespace ic {
namespace {
std::vector<unsigned char> ReadWholeFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return {};
    }
    return std::vector<unsigned char>((std::istreambuf_iterator<char>(file)),
                                      std::istreambuf_iterator<char>());
}

// skip the gzip header, inflate the rest
std::vector<unsigned char> Gunzip(const std::vector<unsigned char>& raw) {
    if (raw.size() < 18 || raw[0] != 0x1f || raw[1] != 0x8b || raw[2] != 0x08) {
        return {};
    }

    const unsigned char flags = raw[3];
    std::size_t cursor = 10;

    if (flags & 0x04) {
        if (cursor + 2 > raw.size()) {
            return {};
        }
        const std::size_t extra = static_cast<std::size_t>(raw[cursor]) |
                                  (static_cast<std::size_t>(raw[cursor + 1]) << 8);
        cursor += 2 + extra;
    }
    if (flags & 0x08) {
        while (cursor < raw.size() && raw[cursor] != 0) {
            ++cursor;
        }
        ++cursor;
    }
    if (flags & 0x10) {
        while (cursor < raw.size() && raw[cursor] != 0) {
            ++cursor;
        }
        ++cursor;
    }
    if (flags & 0x02) {
        cursor += 2;
    }

    if (cursor >= raw.size()) {
        return {};
    }

    int length = 0;
    char* decoded = stbi_zlib_decode_noheader_malloc(
        reinterpret_cast<const char*>(raw.data() + cursor),
        static_cast<int>(raw.size() - cursor), &length);
    if (decoded == nullptr || length <= 0) {
        return {};
    }

    std::vector<unsigned char> out(decoded, decoded + length);
    std::free(decoded);
    return out;
}

std::vector<unsigned char> ReadMaybeGzipped(const std::filesystem::path& path) {
    std::vector<unsigned char> raw = ReadWholeFile(path);
    if (raw.size() > 2 && raw[0] == 0x1f && raw[1] == 0x8b) {
        return Gunzip(raw);
    }
    return raw;
}

// MNIST headers are big-endian
std::uint32_t ReadBigEndian32(const unsigned char* bytes) {
    return (static_cast<std::uint32_t>(bytes[0]) << 24) |
           (static_cast<std::uint32_t>(bytes[1]) << 16) |
           (static_cast<std::uint32_t>(bytes[2]) << 8) | static_cast<std::uint32_t>(bytes[3]);
}

bool NameContains(const std::filesystem::path& path, const char* needle) {
    std::string name = path.filename().string();
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name.find(needle) != std::string::npos;
}

std::filesystem::path FindFile(const std::filesystem::path& directory, const char* needle) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) {
        if (entry.is_regular_file() && NameContains(entry.path(), needle)) {
            return entry.path();
        }
    }
    return {};
}

std::vector<std::string> ReadCifarClassNames(const std::filesystem::path& directory) {
    const std::filesystem::path meta = FindFile(directory, "batches.meta");
    std::vector<std::string> names;

    if (!meta.empty()) {
        std::ifstream file(meta);
        std::string line;
        while (std::getline(file, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
                line.pop_back();
            }
            if (!line.empty()) {
                names.push_back(line);
            }
        }
    }

    if (names.size() != 10) {
        names = {"airplane", "automobile", "bird",  "cat",  "deer",
                 "dog",      "frog",       "horse", "ship", "truck"};
    }
    return names;
}

void FinishTiming(DatasetLoadResult& result,
                  std::chrono::steady_clock::time_point started) {
    result.stats.load_milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
}

}

const char* DatasetFormatName(DatasetFormat format) {
    switch (format) {
        case DatasetFormat::kFolders:
            return "folders";
        case DatasetFormat::kMnist:
            return "MNIST";
        case DatasetFormat::kCifar10:
            return "CIFAR-10";
        case DatasetFormat::kUnknown:
            break;
    }
    return "unknown";
}

DatasetFormat DetectFormat(const std::filesystem::path& directory) {
    std::error_code ec;
    if (!std::filesystem::is_directory(directory, ec)) {
        return DatasetFormat::kUnknown;
    }

    bool has_subdirectory = false;
    for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) {
        if (entry.is_directory()) {
            has_subdirectory = true;
            continue;
        }
        if (!entry.is_regular_file()) {
            continue;
        }
        if (NameContains(entry.path(), "idx3-ubyte")) {
            return DatasetFormat::kMnist;
        }
        if (NameContains(entry.path(), "data_batch") || NameContains(entry.path(), "test_batch")) {
            return DatasetFormat::kCifar10;
        }
    }

    return has_subdirectory ? DatasetFormat::kFolders : DatasetFormat::kUnknown;
}

// images file + labels file
DatasetLoadResult LoadMnist(const std::filesystem::path& directory, const PreprocessSpec& spec,
                            std::size_t max_per_class) {
    DatasetLoadResult result;
    const auto started = std::chrono::steady_clock::now();

    const std::filesystem::path image_path = FindFile(directory, "idx3-ubyte");
    const std::filesystem::path label_path = FindFile(directory, "idx1-ubyte");

    if (image_path.empty() || label_path.empty()) {
        result.error = "MNIST needs both an idx3-ubyte and an idx1-ubyte file";
        return result;
    }

    const std::vector<unsigned char> images = ReadMaybeGzipped(image_path);
    const std::vector<unsigned char> labels = ReadMaybeGzipped(label_path);

    if (images.size() < 16 || labels.size() < 8) {
        result.error = "idx files are too short to be valid";
        return result;
    }
    if (ReadBigEndian32(images.data()) != 2051 || ReadBigEndian32(labels.data()) != 2049) {
        result.error = "idx magic numbers do not match MNIST";
        return result;
    }

    const std::size_t count =
        std::min<std::size_t>(ReadBigEndian32(images.data() + 4), ReadBigEndian32(labels.data() + 4));
    const std::size_t rows = ReadBigEndian32(images.data() + 8);
    const std::size_t columns = ReadBigEndian32(images.data() + 12);
    const std::size_t pixels = rows * columns;

    if (pixels == 0 || images.size() < 16 + count * pixels || labels.size() < 8 + count) {
        result.error = "idx files are truncated";
        return result;
    }

    for (int digit = 0; digit < 10; ++digit) {
        result.dataset.class_names.push_back(std::to_string(digit));
    }

    std::vector<std::size_t> taken(10, 0);
    result.stats.min_width = result.stats.max_width = static_cast<int>(columns);
    result.stats.min_height = result.stats.max_height = static_cast<int>(rows);
    result.stats.bytes_on_disk =
        std::filesystem::file_size(image_path) + std::filesystem::file_size(label_path);

    for (std::size_t i = 0; i < count; ++i) {
        const int label = labels[8 + i];
        if (label < 0 || label > 9) {
            continue;
        }
        if (max_per_class > 0 && taken[static_cast<std::size_t>(label)] >= max_per_class) {
            continue;
        }

        Image image;
        image.width = static_cast<int>(columns);
        image.height = static_cast<int>(rows);
        image.channels = 1;
        image.pixels.assign(images.begin() + static_cast<long long>(16 + i * pixels),
                            images.begin() + static_cast<long long>(16 + (i + 1) * pixels));

        Sample sample;
        sample.image = ApplyPreprocess(image, spec);
        sample.label = label;
        result.dataset.samples.push_back(std::move(sample));
        ++taken[static_cast<std::size_t>(label)];
    }

    if (result.dataset.samples.empty()) {
        result.error = "no samples read from the idx files";
    }

    FinishTiming(result, started);
    return result;
}

// each record: 1 label byte + 3072 pixel bytes, plane by plane
DatasetLoadResult LoadCifar10(const std::filesystem::path& directory,
                              const PreprocessSpec& spec, std::size_t max_per_class) {
    DatasetLoadResult result;
    const auto started = std::chrono::steady_clock::now();

    std::vector<std::filesystem::path> batches;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) {
        if (entry.is_regular_file() && (NameContains(entry.path(), "data_batch") ||
                                        NameContains(entry.path(), "test_batch"))) {
            batches.push_back(entry.path());
        }
    }

    if (batches.empty()) {
        result.error = "no CIFAR-10 batch files found";
        return result;
    }
    std::sort(batches.begin(), batches.end());

    result.dataset.class_names = ReadCifarClassNames(directory);

    constexpr std::size_t kSide = 32;
    constexpr std::size_t kPlane = kSide * kSide;
    constexpr std::size_t kRecord = 1 + kPlane * 3;

    std::vector<std::size_t> taken(result.dataset.class_names.size(), 0);
    result.stats.min_width = result.stats.max_width = static_cast<int>(kSide);
    result.stats.min_height = result.stats.max_height = static_cast<int>(kSide);

    for (const std::filesystem::path& batch : batches) {
        const std::vector<unsigned char> raw = ReadMaybeGzipped(batch);
        result.stats.bytes_on_disk += std::filesystem::file_size(batch, ec);

        if (raw.size() < kRecord) {
            result.skipped.push_back(batch.filename().string());
            continue;
        }

        for (std::size_t offset = 0; offset + kRecord <= raw.size(); offset += kRecord) {
            const int label = raw[offset];
            if (label < 0 ||
                static_cast<std::size_t>(label) >= result.dataset.class_names.size()) {
                continue;
            }
            if (max_per_class > 0 && taken[static_cast<std::size_t>(label)] >= max_per_class) {
                continue;
            }

            Image image;
            image.width = static_cast<int>(kSide);
            image.height = static_cast<int>(kSide);
            image.channels = 3;
            image.pixels.resize(kPlane * 3);

            const unsigned char* red = raw.data() + offset + 1;
            const unsigned char* green = red + kPlane;
            const unsigned char* blue = green + kPlane;
            for (std::size_t p = 0; p < kPlane; ++p) {
                image.pixels[p * 3 + 0] = red[p];
                image.pixels[p * 3 + 1] = green[p];
                image.pixels[p * 3 + 2] = blue[p];
            }

            Sample sample;
            sample.image = ApplyPreprocess(image, spec);
            sample.label = label;
            result.dataset.samples.push_back(std::move(sample));
            ++taken[static_cast<std::size_t>(label)];
        }
    }

    if (result.dataset.samples.empty()) {
        result.error = "no samples read from the CIFAR-10 batches";
    }

    FinishTiming(result, started);
    return result;
}

DatasetLoadResult LoadAnyDataset(const std::filesystem::path& directory,
                                 const PreprocessSpec& spec, std::size_t max_per_class) {
    switch (DetectFormat(directory)) {
        case DatasetFormat::kMnist:
            return LoadMnist(directory, spec, max_per_class);
        case DatasetFormat::kCifar10:
            return LoadCifar10(directory, spec, max_per_class);
        case DatasetFormat::kFolders:
            return LoadDatasetFromDirectory(directory, spec, max_per_class);
        case DatasetFormat::kUnknown:
            break;
    }

    DatasetLoadResult result;
    result.error = "no class subdirectories, idx files or CIFAR batches in " +
                   directory.string();
    return result;
}

}
