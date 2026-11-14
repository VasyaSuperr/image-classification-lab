// Saving and loading trained models.
#pragma once

#include "ic/experiment.h"

#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

namespace ic {
// the readable part: what the model is and how it was trained
struct ModelManifest {
    std::string name;
    std::string classifier;
    std::string features;
    std::string dataset;
    std::vector<std::string> class_names;
    float accuracy = 0.0f;
    float macro_f1 = 0.0f;
    int input_size = 32;
    bool grayscale = false;
    bool equalize = false;
    std::size_t feature_count = 0;
    std::string created;
    std::string weights_file;
    std::size_t weights_bytes = 0;
    std::string extractor_file;
};

PreprocessSpec ManifestPreprocess(const ModelManifest& manifest);

struct SavedModel {
    ModelManifest manifest;
    std::filesystem::path manifest_path;
};

std::string ToJson(const ModelManifest& manifest);
bool FromJson(const std::string& text, ModelManifest& manifest);

// weights file + JSON manifest (+ PCA basis)
bool SaveModel(const std::filesystem::path& directory, const std::string& name,
               const Classifier& classifier, ModelManifest manifest, std::string* error,
               const FeatureExtractor* extractor = nullptr);

std::vector<SavedModel> ListModels(const std::filesystem::path& directory);

// refuses a model whose files do not match
bool LoadModel(const std::filesystem::path& manifest_path, ModelManifest& manifest,
               std::unique_ptr<Classifier>& classifier, std::string* error,
               std::unique_ptr<FeatureExtractor>* extractor = nullptr);

bool DeleteModel(const SavedModel& model, std::string* error);

ClassifierKind ClassifierKindFromName(const std::string& name, bool* found = nullptr);
FeatureKind FeatureKindFromName(const std::string& name, bool* found = nullptr);

}
