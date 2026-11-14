#include "active_model.h"

namespace gui {

void ActiveModel::Set(std::shared_ptr<ic::Classifier> classifier,
                      std::shared_ptr<ic::FeatureExtractor> extractor,
                      const ic::PreprocessSpec& preprocess,
                      std::vector<std::string> class_names, std::string description) {
    classifier_ = std::move(classifier);
    extractor_ = std::move(extractor);
    preprocess_ = preprocess;
    class_names_ = std::move(class_names);
    description_ = std::move(description);
}

void ActiveModel::Clear() {
    classifier_.reset();
    extractor_.reset();
    class_names_.clear();
    description_.clear();
}

ic::Prediction ActiveModel::Classify(const ic::Image& image) const {
    if (!Ready() || image.Empty()) {
        return {};
    }

    const ic::Image prepared = ic::ApplyPreprocess(image, preprocess_);
    const std::vector<float> features = extractor_->Transform(prepared);
    return classifier_->Predict(features.data(), features.size());
}

}  // namespace gui
