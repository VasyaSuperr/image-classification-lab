// Dataset cache on disk.
#include "ic/dataset_cache.h"

#include "ic/dataset_formats.h"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace ic {
namespace {
constexpr char kMagic[4] = {'I', 'C', 'D', 'C'};
constexpr std::uint32_t kVersion = 2;

// FNV-1a
void HashBytes(std::uint64_t& hash, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
}

template <typename T>
void HashValue(std::uint64_t& hash, const T& value) {
    HashBytes(hash, &value, sizeof(value));
}

std::filesystem::path CachePath(const std::filesystem::path& directory, std::uint64_t key) {
    std::ostringstream name;
    name << std::hex << std::setw(16) << std::setfill('0') << key << ".icdc";
    return directory / name.str();
}

template <typename T>
void Write(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

template <typename T>
bool Read(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    return !in.fail();
}

}

// path + settings + number, size and newest time of the files
std::uint64_t CacheKey(const std::filesystem::path& root, const PreprocessSpec& spec,
                       std::size_t max_per_class) {
    std::uint64_t hash = 14695981039346656037ULL;

    const std::string root_text = root.string();
    HashBytes(hash, root_text.data(), root_text.size());
    HashValue(hash, spec.size);
    HashValue(hash, spec.grayscale);
    HashValue(hash, spec.equalize);
    HashValue(hash, max_per_class);

    std::uint64_t file_count = 0;
    std::uint64_t total_bytes = 0;
    std::int64_t newest = 0;

    std::error_code ec;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(root, ec)) {
        if (ec) {
            break;
        }
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        ++file_count;
        total_bytes += entry.file_size(ec);

        const auto written = entry.last_write_time(ec).time_since_epoch().count();
        if (written > newest) {
            newest = written;
        }
    }

    HashValue(hash, file_count);
    HashValue(hash, total_bytes);
    HashValue(hash, newest);

    return hash;
}

bool LoadCachedDataset(const std::filesystem::path& cache_directory, std::uint64_t key,
                       Dataset& dataset, DatasetStats& stats) {
    std::ifstream in(CachePath(cache_directory, key), std::ios::binary);
    if (!in) {
        return false;
    }

    char magic[4] = {};
    in.read(magic, 4);
    if (std::memcmp(magic, kMagic, 4) != 0) {
        return false;
    }

    std::uint32_t version = 0;
    std::uint64_t stored_key = 0;
    std::uint32_t samples = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t channels = 0;
    std::uint32_t class_count = 0;

    if (!Read(in, version) || version != kVersion || !Read(in, stored_key) ||
        stored_key != key || !Read(in, samples) || !Read(in, width) || !Read(in, height) ||
        !Read(in, channels) || !Read(in, class_count)) {
        return false;
    }

    if (!Read(in, stats)) {
        return false;
    }

    Dataset loaded;
    loaded.class_names.reserve(class_count);
    for (std::uint32_t i = 0; i < class_count; ++i) {
        std::uint32_t length = 0;
        if (!Read(in, length) || length > 4096) {
            return false;
        }
        std::string name(length, '\0');
        in.read(name.data(), length);
        if (in.fail()) {
            return false;
        }
        loaded.class_names.push_back(std::move(name));
    }

    const std::size_t pixels =
        static_cast<std::size_t>(width) * height * channels;
    loaded.samples.resize(samples);

    for (std::uint32_t i = 0; i < samples; ++i) {
        std::int32_t label = 0;
        if (!Read(in, label)) {
            return false;
        }

        Image image;
        image.width = static_cast<int>(width);
        image.height = static_cast<int>(height);
        image.channels = static_cast<int>(channels);
        image.pixels.resize(pixels);
        in.read(reinterpret_cast<char*>(image.pixels.data()),
                static_cast<std::streamsize>(pixels));
        if (in.fail()) {
            return false;
        }

        loaded.samples[i].label = label;
        loaded.samples[i].image = std::move(image);
    }

    dataset = std::move(loaded);
    return true;
}

bool SaveCachedDataset(const std::filesystem::path& cache_directory, std::uint64_t key,
                       const Dataset& dataset, const DatasetStats& stats) {
    if (dataset.Empty()) {
        return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(cache_directory, ec);

    const Image& first = dataset.samples.front().image;

    std::ofstream out(CachePath(cache_directory, key), std::ios::binary);
    if (!out) {
        return false;
    }

    out.write(kMagic, 4);
    Write(out, kVersion);
    Write(out, key);
    Write(out, static_cast<std::uint32_t>(dataset.samples.size()));
    Write(out, static_cast<std::uint32_t>(first.width));
    Write(out, static_cast<std::uint32_t>(first.height));
    Write(out, static_cast<std::uint32_t>(first.channels));
    Write(out, static_cast<std::uint32_t>(dataset.class_names.size()));
    Write(out, stats);

    for (const std::string& name : dataset.class_names) {
        Write(out, static_cast<std::uint32_t>(name.size()));
        out.write(name.data(), static_cast<std::streamsize>(name.size()));
    }

    for (const Sample& sample : dataset.samples) {
        Write(out, static_cast<std::int32_t>(sample.label));
        out.write(reinterpret_cast<const char*>(sample.image.pixels.data()),
                  static_cast<std::streamsize>(sample.image.pixels.size()));
    }

    return out.good();
}

DatasetLoadResult LoadDatasetCached(const std::filesystem::path& root,
                                    const PreprocessSpec& spec, std::size_t max_per_class,
                                    const std::filesystem::path& cache_directory,
                                    bool* was_cache_hit) {
    if (was_cache_hit != nullptr) {
        *was_cache_hit = false;
    }

    const auto started = std::chrono::steady_clock::now();
    const std::uint64_t key = CacheKey(root, spec, max_per_class);

    DatasetLoadResult result;
    if (LoadCachedDataset(cache_directory, key, result.dataset, result.stats)) {
        if (was_cache_hit != nullptr) {
            *was_cache_hit = true;
        }
        result.from_cache = true;
        result.stats.load_milliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                      started)
                .count();
        return result;
    }

    result = LoadAnyDataset(root, spec, max_per_class);
    if (result.Ok()) {
        SaveCachedDataset(cache_directory, key, result.dataset, result.stats);
    }
    return result;
}

}
