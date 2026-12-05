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
#include "common_types.h"

namespace ic {
namespace {
float Dot(const float* a, const float* b, Index count) {
    float sum = 0.0f;
    for (const Index i : Indices(count)) {
        sum += a[i] * b[i];
    }
    return sum;
}

void Normalise(FloatVec& vector) {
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

// центруємо дані й послідовно шукаємо головні напрямки
void PcaExtractor::Fit(const Dataset& dataset, const IndexVec& rows) {
    mean_.assign(input_size_, 0.0f);
    components_data_.assign(AsIndex(components_) * input_size_, 0.0f);

    if (dataset.samples.empty() || rows.empty()) {
        return;
    }

    IndexVec chosen = rows;
    if (chosen.size() > params_.max_fit_samples) {
        std::mt19937 picker(params_.seed);
        std::shuffle(chosen.begin(), chosen.end(), picker);
        chosen.resize(params_.max_fit_samples);
    }

    const Index sample_count = chosen.size();
    FloatVec data(sample_count * input_size_, 0.0f);

    ParallelFor(
        sample_count,
        [&](Index i) {
            const FloatVec features =
                raw_->Transform(dataset.samples[chosen[i]].image);
            const Index count = std::min(features.size(), input_size_);
            std::copy_n(features.begin(), count, data.begin() + i * input_size_);
        },
        params_.thread_count);

    for (const Index i : Indices(sample_count)) {
        const float* row = data.data() + i * input_size_;
        for (const Index c : Indices(input_size_)) {
            mean_[c] += row[c];
        }
    }
    for (float& value : mean_) {
        value /= AsFloat(sample_count);
    }

    for (const Index i : Indices(sample_count)) {
        float* row = data.data() + i * input_size_;
        for (const Index c : Indices(input_size_)) {
            row[c] -= mean_[c];
        }
    }

    std::mt19937 rng(params_.seed);
    std::normal_distribution<float> noise(0.0f, 1.0f);

    FloatVec candidate(input_size_, 0.0f);
    FloatVec projections(sample_count, 0.0f);

    for (const int component : Steps(components_)) {
        for (float& value : candidate) {
            value = noise(rng);
        }
        Normalise(candidate);

        for ([[maybe_unused]] const int iteration : Steps(params_.power_iterations)) {
            ParallelFor(
                sample_count,
                [&](Index i) {
                    projections[i] = Dot(data.data() + i * input_size_, candidate.data(),
                                         input_size_);
                },
                params_.thread_count);

            FloatVec next(input_size_, 0.0f);
            for (const Index i : Indices(sample_count)) {
                const float weight = projections[i];
                const float* row = data.data() + i * input_size_;
                for (const Index c : Indices(input_size_)) {
                    next[c] += weight * row[c];
                }
            }

            Normalise(next);
            candidate = std::move(next);
        }

        std::copy(candidate.begin(), candidate.end(),
                  components_data_.begin() +
                      AsIndex(component) * input_size_);

        ParallelFor(
            sample_count,
            [&](Index i) {
                float* row = data.data() + i * input_size_;
                const float weight = Dot(row, candidate.data(), input_size_);
                for (const Index c : Indices(input_size_)) {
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
    FloatVec mean;
    FloatVec data;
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

// проєкції різниці (зображення - середнє) на всі напрямки
FloatVec PcaExtractor::Transform(const Image& image) const {
    FloatVec projected(AsIndex(components_), 0.0f);
    if (components_data_.empty()) {
        return projected;
    }

    FloatVec raw = raw_->Transform(image);
    raw.resize(input_size_, 0.0f);
    for (const Index c : Indices(input_size_)) {
        raw[c] -= mean_[c];
    }

    for (const int component : Steps(components_)) {
        projected[AsIndex(component)] =
            Dot(raw.data(),
                components_data_.data() + AsIndex(component) * input_size_,
                input_size_);
    }

    return projected;
}

}
