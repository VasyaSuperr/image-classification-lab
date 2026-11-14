// Principal component analysis of raw pixels.
#pragma once

#include "ic/features.h"

namespace ic {
struct PcaParams {
    int components = 32;
    int power_iterations = 24;
    std::size_t max_fit_samples = 2000;
    int thread_count = 1;
    std::uint32_t seed = 1;
};

// power iteration with deflation, no covariance matrix
class PcaExtractor : public FeatureExtractor {
public:
    PcaExtractor(const PreprocessSpec& spec, const PcaParams& params);

    bool RequiresFit() const override { return true; }
    void Fit(const Dataset& dataset, const std::vector<std::size_t>& rows) override;
    void Serialise(std::ostream& out) const override;
    bool Deserialise(std::istream& in) override;
    std::vector<float> Transform(const Image& image) const override;
    std::size_t OutputSize() const override { return static_cast<std::size_t>(components_); }
    std::string Name() const override { return "PCA"; }

    const std::vector<float>& Mean() const { return mean_; }
    const std::vector<float>& Components() const { return components_data_; }
    std::size_t InputSize() const { return input_size_; }

private:
    PreprocessSpec spec_;
    PcaParams params_;
    std::unique_ptr<FeatureExtractor> raw_;
    std::vector<float> mean_;
    std::vector<float> components_data_;
    std::size_t input_size_ = 0;
    int components_ = 0;
};

}
