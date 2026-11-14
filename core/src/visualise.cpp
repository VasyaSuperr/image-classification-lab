// Weight heat maps.
#include "ic/visualise.h"

#include "ic/mlp.h"
#include "ic/softmax.h"
#include "ic/svm.h"

#include <algorithm>
#include <cmath>

namespace ic {
namespace {
std::uint8_t ToByte(float value) {
    return static_cast<std::uint8_t>(std::clamp(value, 0.0f, 255.0f));
}

}

bool HasClassWeights(const Classifier& classifier) {
    return dynamic_cast<const SoftmaxClassifier*>(&classifier) != nullptr ||
           dynamic_cast<const SvmClassifier*>(&classifier) != nullptr ||
           dynamic_cast<const MlpClassifier*>(&classifier) != nullptr;
}

std::vector<float> ClassWeights(const Classifier& classifier, std::size_t class_index) {
    if (const auto* softmax = dynamic_cast<const SoftmaxClassifier*>(&classifier)) {
        const std::size_t columns = softmax->Columns();
        const std::vector<float>& weights = softmax->Weights();
        if (columns == 0 || (class_index + 1) * columns > weights.size()) {
            return {};
        }
        return std::vector<float>(weights.begin() + static_cast<long long>(class_index * columns),
                                  weights.begin() +
                                      static_cast<long long>((class_index + 1) * columns));
    }

    if (const auto* svm = dynamic_cast<const SvmClassifier*>(&classifier)) {
        const std::size_t columns = svm->Columns();
        const std::vector<float>& weights = svm->Weights();
        if (columns == 0 || (class_index + 1) * columns > weights.size()) {
            return {};
        }
        return std::vector<float>(weights.begin() + static_cast<long long>(class_index * columns),
                                  weights.begin() +
                                      static_cast<long long>((class_index + 1) * columns));
    }

    if (const auto* mlp = dynamic_cast<const MlpClassifier*>(&classifier)) {
        const std::vector<MlpClassifier::Layer>& layers = mlp->Layers();
        if (layers.empty()) {
            return {};
        }
        const MlpClassifier::Layer& first = layers.front();
        if ((class_index + 1) * first.inputs > first.weights.size()) {
            return {};
        }
        return std::vector<float>(
            first.weights.begin() + static_cast<long long>(class_index * first.inputs),
            first.weights.begin() + static_cast<long long>((class_index + 1) * first.inputs));
    }

    return {};
}

std::vector<float> PixelSpread(const Dataset& dataset) {
    if (dataset.Empty()) {
        return {};
    }
    const std::size_t columns = dataset.samples.front().image.pixels.size();
    std::vector<double> sum(columns, 0.0);
    std::vector<double> squares(columns, 0.0);
    std::size_t counted = 0;
    for (const Sample& sample : dataset.samples) {
        if (sample.image.pixels.size() != columns) {
            continue;
        }
        for (std::size_t c = 0; c < columns; ++c) {
            const double value = sample.image.pixels[c] / 255.0;
            sum[c] += value;
            squares[c] += value * value;
        }
        ++counted;
    }

    std::vector<float> spread(columns, 0.0f);
    if (counted == 0) {
        return spread;
    }
    const double count = static_cast<double>(counted);
    for (std::size_t c = 0; c < columns; ++c) {
        const double mean = sum[c] / count;
        spread[c] = static_cast<float>(std::sqrt(std::max(0.0, squares[c] / count - mean * mean)));
    }
    return spread;
}

Image WeightsToHeatmap(const std::vector<float>& weights, int size, int channels) {
    Image image;
    if (weights.empty() || size <= 0) {
        return image;
    }

    std::vector<float> magnitudes(weights.size());
    std::transform(weights.begin(), weights.end(), magnitudes.begin(),
                   [](float weight) { return std::abs(weight); });
    const std::size_t rank = (magnitudes.size() - 1) * 99 / 100;
    std::nth_element(magnitudes.begin(), magnitudes.begin() + static_cast<long long>(rank),
                     magnitudes.end());
    float largest = magnitudes[rank];
    if (largest <= 0.0f) {
        largest = *std::max_element(magnitudes.begin(), magnitudes.end());
    }
    if (largest <= 0.0f) {
        largest = 1.0f;
    }

    image.width = size;
    image.height = size;
    image.channels = 3;
    image.pixels.assign(static_cast<std::size_t>(size) * size * 3, 128);

    const std::size_t pixel_count = static_cast<std::size_t>(size) * size;
    for (std::size_t i = 0; i < pixel_count; ++i) {
        float value = 0.0f;
        int counted = 0;
        for (int c = 0; c < channels; ++c) {
            const std::size_t index = i * static_cast<std::size_t>(channels) + c;
            if (index < weights.size()) {
                value += weights[index];
                ++counted;
            }
        }
        if (counted == 0) {
            continue;
        }
        value /= static_cast<float>(counted);

        const float normalised = std::clamp(value / largest, -1.0f, 1.0f);
        const float magnitude = std::abs(normalised) * 255.0f;

        std::uint8_t* pixel = image.pixels.data() + i * 3;
        if (normalised >= 0.0f) {
            pixel[0] = ToByte(128.0f + magnitude * 0.5f);
            pixel[1] = ToByte(128.0f - magnitude * 0.35f);
            pixel[2] = ToByte(128.0f - magnitude * 0.5f);
        } else {
            pixel[0] = ToByte(128.0f - magnitude * 0.5f);
            pixel[1] = ToByte(128.0f - magnitude * 0.35f);
            pixel[2] = ToByte(128.0f + magnitude * 0.5f);
        }
    }

    return image;
}

}
