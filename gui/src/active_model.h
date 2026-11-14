#pragma once

#include "ic/classifier.h"
#include "ic/dataset.h"
#include "ic/features.h"

#include <memory>
#include <string>
#include <vector>

namespace gui {

// The model the image panel classifies with. Training fills it after a run and the
// model browser replaces it when a saved model is loaded, so both paths lead to the
// same place.
class ActiveModel {
public:
    void Set(std::shared_ptr<ic::Classifier> classifier,
             std::shared_ptr<ic::FeatureExtractor> extractor,
             const ic::PreprocessSpec& preprocess, std::vector<std::string> class_names,
             std::string description);

    void Clear();

    bool Ready() const { return classifier_ != nullptr && extractor_ != nullptr; }
    const std::string& Description() const { return description_; }
    const std::vector<std::string>& ClassNames() const { return class_names_; }
    const ic::PreprocessSpec& Preprocess() const { return preprocess_; }
    const std::shared_ptr<ic::Classifier>& Model() const { return classifier_; }
    const std::shared_ptr<ic::FeatureExtractor>& Extractor() const { return extractor_; }

    // Applies the same preprocessing and feature extraction the model was trained
    // with, then classifies. Returns an empty prediction when nothing is loaded.
    ic::Prediction Classify(const ic::Image& image) const;

private:
    std::shared_ptr<ic::Classifier> classifier_;
    std::shared_ptr<ic::FeatureExtractor> extractor_;
    ic::PreprocessSpec preprocess_;
    std::vector<std::string> class_names_;
    std::string description_;
};

}  // namespace gui
