// PCA by power iteration.
#include "ic/pca.h"

#include "ic/classifier.h"
#include "ic/parallel.h"

#include <algorithm>
#include <cmath>
#include <istream>
#include <numeric>
#include <ostream>
#include <random>

namespace ic {
namespace {
float Dot(const float* a, const float* b, std::size_t count) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void Normalise(std::vector<float>& vector) {
    float norm = 0.0f;
    for (float value : vector) {
        norm += value * value;
    }
    norm = std::sqrt(norm);
    if (norm <= 1e-12f) {
        return;
    }
    for (float& value : vector) {
        value /= norm;
    }
}

}

PcaExtractor::PcaExtractor(const PreprocessSpec& spec, const PcaParams& params)
    : spec_(spec), params_(params), raw_(MakeExtractor(FeatureKind::kRawPixels, spec)) {
    input_size_ = raw_->OutputSize();
    components_ = std::clamp(params.components, 1, static_cast<int>(input_size_));
}

// centre the data, then find the directions one by one
void PcaExtractor::Fit(const Dataset& dataset, const std::vector<std::size_t>& rows) {
    mean_.assign(input_size_, 0.0f);
    components_data_.assign(static_cast<std::size_t>(components_) * input_size_, 0.0f);

    if (dataset.samples.empty() || rows.empty()) {
        return;
    }

    std::vector<std::size_t> chosen = rows;
    if (chosen.size() > params_.max_fit_samples) {
        std::mt19937 picker(params_.seed);
        std::shuffle(chosen.begin(), chosen.end(), picker);
        chosen.resize(params_.max_fit_samples);
    }

    const std::size_t sample_count = chosen.size();
    std::vector<float> data(sample_count * input_size_, 0.0f);

    ParallelFor(
        sample_count,
        [&](std::size_t i) {
            const std::vector<float> features =
                raw_->Transform(dataset.samples[chosen[i]].image);
            const std::size_t count = std::min(features.size(), input_size_);
            std::copy_n(features.begin(), count, data.begin() + i * input_size_);
        },
        params_.thread_count);

    for (std::size_t i = 0; i < sample_count; ++i) {
        const float* row = data.data() + i * input_size_;
        for (std::size_t c = 0; c < input_size_; ++c) {
            mean_[c] += row[c];
        }
    }
    for (float& value : mean_) {
        value /= static_cast<float>(sample_count);
    }

    for (std::size_t i = 0; i < sample_count; ++i) {
        float* row = data.data() + i * input_size_;
        for (std::size_t c = 0; c < input_size_; ++c) {
            row[c] -= mean_[c];
        }
    }

    std::mt19937 rng(params_.seed);
    std::normal_distribution<float> noise(0.0f, 1.0f);

    std::vector<float> candidate(input_size_, 0.0f);
    std::vector<float> projections(sample_count, 0.0f);

    for (int component = 0; component < components_; ++component) {
        for (float& value : candidate) {
            value = noise(rng);
        }
        Normalise(candidate);

        for (int iteration = 0; iteration < params_.power_iterations; ++iteration) {
            ParallelFor(
                sample_count,
                [&](std::size_t i) {
                    projections[i] = Dot(data.data() + i * input_size_, candidate.data(),
                                         input_size_);
                },
                params_.thread_count);

            std::vector<float> next(input_size_, 0.0f);
            for (std::size_t i = 0; i < sample_count; ++i) {
                const float weight = projections[i];
                const float* row = data.data() + i * input_size_;
                for (std::size_t c = 0; c < input_size_; ++c) {
                    next[c] += weight * row[c];
                }
            }

            Normalise(next);
            candidate = std::move(next);
        }

        std::copy(candidate.begin(), candidate.end(),
                  components_data_.begin() +
                      static_cast<std::size_t>(component) * input_size_);

        ParallelFor(
            sample_count,
            [&](std::size_t i) {
                float* row = data.data() + i * input_size_;
                const float weight = Dot(row, candidate.data(), input_size_);
                for (std::size_t c = 0; c < input_size_; ++c) {
                    row[c] -= weight * candidate[c];
                }
            },
            params_.thread_count);
    }
}

void PcaExtractor::Serialise(std::ostream& out) const {
    WriteScalar(out, static_cast<std::uint64_t>(components_));
    WriteScalar(out, static_cast<std::uint64_t>(input_size_));
    WriteFloats(out, mean_);
    WriteFloats(out, components_data_);
}

bool PcaExtractor::Deserialise(std::istream& in) {
    std::uint64_t components = 0;
    std::uint64_t input_size = 0;
    std::vector<float> mean;
    std::vector<float> data;
    if (!ReadScalar(in, components) || !ReadScalar(in, input_size) ||
        !ReadFloats(in, mean) || !ReadFloats(in, data)) {
        return false;
    }

    if (input_size != input_size_ || components == 0 || components > input_size ||
        mean.size() != input_size_ || data.size() != components * input_size) {
        return false;
    }

    components_ = static_cast<int>(components);
    mean_ = std::move(mean);
    components_data_ = std::move(data);
    return true;
}

// projection of (image - mean) onto every direction
std::vector<float> PcaExtractor::Transform(const Image& image) const {
    std::vector<float> projected(static_cast<std::size_t>(components_), 0.0f);
    if (components_data_.empty()) {
        return projected;
    }

    std::vector<float> raw = raw_->Transform(image);
    raw.resize(input_size_, 0.0f);
    for (std::size_t c = 0; c < input_size_; ++c) {
        raw[c] -= mean_[c];
    }

    for (int component = 0; component < components_; ++component) {
        projected[static_cast<std::size_t>(component)] =
            Dot(raw.data(),
                components_data_.data() + static_cast<std::size_t>(component) * input_size_,
                input_size_);
    }

    return projected;
}

}
