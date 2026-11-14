// Writes features and folds to a file for the scikit-learn check.
#pragma once

#include "ic/experiment.h"

#include <filesystem>
#include <string>

namespace ic {
bool ExportFeatures(const std::filesystem::path& path, const Dataset& dataset,
                    const PreprocessSpec& preprocess, const ExperimentSpec& spec,
                    std::string* error);

}
