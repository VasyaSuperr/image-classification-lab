// MNIST and CIFAR-10 in their own file formats.
#pragma once

#include "ic/dataset.h"

#include <filesystem>

namespace ic {
enum class DatasetFormat {
    kUnknown,
    kFolders,
    kMnist,
    kCifar10,
};

const char* DatasetFormatName(DatasetFormat format);

// looks at what is in the folder
DatasetFormat DetectFormat(const std::filesystem::path& directory);

DatasetLoadResult LoadMnist(const std::filesystem::path& directory, const PreprocessSpec& spec,
                            std::size_t max_per_class = 0);

DatasetLoadResult LoadCifar10(const std::filesystem::path& directory,
                              const PreprocessSpec& spec, std::size_t max_per_class = 0);

// picks the right loader
DatasetLoadResult LoadAnyDataset(const std::filesystem::path& directory,
                                 const PreprocessSpec& spec, std::size_t max_per_class = 0);

}
