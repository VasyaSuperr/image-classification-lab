// Loading a dataset from class folders.
#include "ic/dataset.h"

#include "ic/image_io.h"
#include "ic/preprocess.h"

#include <algorithm>
#include <chrono>

namespace ic {
namespace {
bool HasImageExtension(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    return extension == ".png" || extension == ".jpg" || extension == ".jpeg" ||
           extension == ".bmp" || extension == ".tga";
}

Image ForceChannels(const Image& image, int channels) {
    if (image.channels == channels) {
        return image;
    }
    if (channels == 1) {
        return ToGrayscale(image);
    }

    Image expanded;
    expanded.width = image.width;
    expanded.height = image.height;
    expanded.channels = channels;
    expanded.pixels.resize(static_cast<std::size_t>(image.width) * image.height * channels);

    const std::size_t count = static_cast<std::size_t>(image.width) * image.height;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint8_t* src = image.pixels.data() + i * image.channels;
        std::uint8_t* dst = expanded.pixels.data() + i * channels;
        for (int c = 0; c < channels; ++c) {
            dst[c] = image.channels >= 3 ? src[c] : src[0];
        }
    }

    return expanded;
}

}

std::vector<std::size_t> Dataset::CountsPerClass() const {
    std::vector<std::size_t> counts(class_names.size(), 0);
    for (const Sample& sample : samples) {
        if (sample.label >= 0 && static_cast<std::size_t>(sample.label) < counts.size()) {
            ++counts[static_cast<std::size_t>(sample.label)];
        }
    }
    return counts;
}

// resize, greyscale, equalise
Image ApplyPreprocess(const Image& image, const PreprocessSpec& spec) {
    if (image.Empty()) {
        return Image{};
    }

    Image result = ForceChannels(image, spec.Channels());
    result = Resize(result, spec.size, spec.size);
    if (spec.equalize) {
        result = EqualizeHistogram(result);
    }
    return result;
}

// files that fail to decode are skipped and counted
DatasetLoadResult LoadDatasetFromDirectory(const std::filesystem::path& root,
                                           const PreprocessSpec& spec,
                                           std::size_t max_per_class) {
    DatasetLoadResult result;
    const auto started = std::chrono::steady_clock::now();

    std::error_code ec;
    if (!std::filesystem::is_directory(root, ec)) {
        result.error = "not a directory: " + root.string();
        return result;
    }

    std::vector<std::filesystem::path> class_dirs;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (entry.is_directory()) {
            class_dirs.push_back(entry.path());
        }
    }
    if (class_dirs.empty()) {
        result.error = "no class subdirectories found in " + root.string();
        return result;
    }

    std::sort(class_dirs.begin(), class_dirs.end());

    for (int label = 0; label < static_cast<int>(class_dirs.size()); ++label) {
        const std::filesystem::path& dir = class_dirs[static_cast<std::size_t>(label)];
        result.dataset.class_names.push_back(dir.filename().string());

        std::size_t taken = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file() || !HasImageExtension(entry.path())) {
                continue;
            }
            if (max_per_class > 0 && taken >= max_per_class) {
                break;
            }

            LoadResult loaded = LoadImage(entry.path());
            if (!loaded.Ok()) {
                result.skipped.push_back(entry.path().filename().string());
                continue;
            }

            DatasetStats& stats = result.stats;
            if (stats.max_width == 0) {
                stats.min_width = stats.max_width = loaded.image.width;
                stats.min_height = stats.max_height = loaded.image.height;
            } else {
                stats.min_width = std::min(stats.min_width, loaded.image.width);
                stats.max_width = std::max(stats.max_width, loaded.image.width);
                stats.min_height = std::min(stats.min_height, loaded.image.height);
                stats.max_height = std::max(stats.max_height, loaded.image.height);
            }
            stats.bytes_on_disk += static_cast<std::size_t>(
                std::filesystem::file_size(entry.path(), ec));

            Sample sample;
            sample.image = ApplyPreprocess(loaded.image, spec);
            sample.label = label;
            result.dataset.samples.push_back(std::move(sample));
            ++taken;
        }
    }

    if (result.dataset.samples.empty()) {
        result.error = "no readable images found in " + root.string();
    }

    result.stats.load_milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();

    return result;
}

}
