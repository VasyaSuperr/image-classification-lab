// Prepared datasets saved to disk so the next start is fast.
#pragma once

#include "ic/dataset.h"

#include <cstdint>
#include <filesystem>

namespace ic {
// changes when the settings or the files change
std::uint64_t CacheKey(const std::filesystem::path& root, const PreprocessSpec& spec,
                       std::size_t max_per_class);

bool LoadCachedDataset(const std::filesystem::path& cache_directory, std::uint64_t key,
                       Dataset& dataset, DatasetStats& stats);

bool SaveCachedDataset(const std::filesystem::path& cache_directory, std::uint64_t key,
                       const Dataset& dataset, const DatasetStats& stats);

// from the cache if it is fresh, else load and save
DatasetLoadResult LoadDatasetCached(const std::filesystem::path& root,
                                    const PreprocessSpec& spec, std::size_t max_per_class,
                                    const std::filesystem::path& cache_directory,
                                    bool* was_cache_hit = nullptr);

}
