// Images with labels and the settings they are prepared with.
#pragma once

#include "ic/image.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace ic {
// one image and its class
struct Sample {
    Image image;
    int label = 0;
};

struct Dataset {
    std::vector<Sample> samples;
    std::vector<std::string> class_names;

    bool Empty() const { return samples.empty(); }
    std::size_t ClassCount() const { return class_names.size(); }
    std::vector<std::size_t> CountsPerClass() const;
};

// size, greyscale, equalisation, per-class limit
struct PreprocessSpec {
    int size = 32;
    bool grayscale = false;
    bool equalize = false;

    int Channels() const { return grayscale ? 1 : 3; }
    int FeatureCount() const { return size * size * Channels(); }
};

// the same steps for training images and for a new one
Image ApplyPreprocess(const Image& image, const PreprocessSpec& spec);

struct DatasetStats {
    int min_width = 0;
    int max_width = 0;
    int min_height = 0;
    int max_height = 0;
    std::size_t bytes_on_disk = 0;
    double load_milliseconds = 0.0;
};

struct DatasetLoadResult {
    Dataset dataset;
    DatasetStats stats;
    std::string error;
    std::vector<std::string> skipped;
    bool from_cache = false;

    bool Ok() const { return error.empty(); }
};

// folder name = class name
DatasetLoadResult LoadDatasetFromDirectory(const std::filesystem::path& root,
                                           const PreprocessSpec& spec,
                                           std::size_t max_per_class = 0);

}
