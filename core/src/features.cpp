// Raw pixels, HOG and colour histogram.
#include "ic/features.h"

#include "ic/parallel.h"
#include "ic/pca.h"
#include "ic/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include "common_types.h"

namespace ic {
namespace {
// яскравість кожного пікселя ділимо на 255
class RawPixelExtractor : public FeatureExtractor {
public:
    explicit RawPixelExtractor(const PreprocessSpec& spec)
        : output_size_(AsIndex(spec.FeatureCount())) {}

    FloatVec Transform(const Image& image) const override {
        FloatVec features(output_size_, 0.0f);
        const Index count = std::min(output_size_, image.pixels.size());
        for (const Index i : Indices(count)) {
            features[i] = AsFloat(image.pixels[i]) / 255.0f;
        }
        return features;
    }

    Index OutputSize() const override { return output_size_; }
    std::string Name() const override { return "Raw pixels"; }

private:
    Index output_size_;
};

// гістограми клітинок, нормовані в межах блоків 2x2
class HogExtractor : public FeatureExtractor {
public:
    HogExtractor(const PreprocessSpec& spec, int cell_size)
        : cell_size_(std::max(1, cell_size)) {
        cells_x_ = std::max(1, spec.size / cell_size_);
        cells_y_ = cells_x_;
        blocks_x_ = std::max(1, cells_x_ - 1);
        blocks_y_ = std::max(1, cells_y_ - 1);
        output_size_ = AsIndex(blocks_x_) * blocks_y_ * 4 * kBins;
    }

    FloatVec Transform(const Image& image) const override {
        const FloatVec cells = HogCellHistograms(image, cells_x_, cells_y_, cell_size_);

        FloatVec features;
        features.reserve(output_size_);

        for (const int by : Steps(blocks_y_)) {
            for (const int bx : Steps(blocks_x_)) {
                std::array<float, 4 * kBins> block{};
                Index offset = 0;

                for (const int dy : Steps(2)) {
                    for (const int dx : Steps(2)) {
                        const int cx = std::min(bx + dx, cells_x_ - 1);
                        const int cy = std::min(by + dy, cells_y_ - 1);
                        const Index base =
                            (AsIndex(cy) * cells_x_ + cx) * kBins;
                        for (const int b : Steps(kBins)) {
                            block[offset++] = cells[base + b];
                        }
                    }
                }

                float norm = 0.0f;
                for (float value : block) {
                    norm += value * value;
                }
                norm = std::sqrt(norm) + 1e-6f;

                for (float value : block) {
                    features.push_back(value / norm);
                }
            }
        }

        features.resize(output_size_, 0.0f);
        return features;
    }

    Index OutputSize() const override { return output_size_; }
    std::string Name() const override { return "HOG"; }

private:
    static constexpr int kBins = kHogBins;

    int cell_size_ = kHogCellSize;
    int cells_x_ = 0;
    int cells_y_ = 0;
    int blocks_x_ = 0;
    int blocks_y_ = 0;
    Index output_size_ = 0;
};

// для кожного каналу: частка пікселів у кожному з 32 діапазонів яскравості
class ColorHistogramExtractor : public FeatureExtractor {
public:
    explicit ColorHistogramExtractor(const PreprocessSpec& spec)
        : channels_(spec.Channels()),
          output_size_(AsIndex(spec.Channels()) * kBins) {}

    FloatVec Transform(const Image& image) const override {
        FloatVec features(output_size_, 0.0f);
        if (image.Empty()) {
            return features;
        }

        const Index pixel_count = AsIndex(image.width) * image.height;

        for (const Index i : Indices(pixel_count)) {
            for (int c = 0; c < channels_ && c < image.channels; ++c) {
                const std::uint8_t value = image.pixels[i * image.channels + c];
                const int bin = std::min(value * kBins / 256, kBins - 1);
                features[AsIndex(c) * kBins + bin] += 1.0f;
            }
        }

        for (float& value : features) {
            value /= AsFloat(pixel_count);
        }
        return features;
    }

    Index OutputSize() const override { return output_size_; }
    std::string Name() const override { return "Colour histogram"; }

private:
    static constexpr int kBins = 32;

    int channels_ = 3;
    Index output_size_ = 0;
};

}

// напрямок градієнта у 9 кошиках, вага - модуль градієнта
FloatVec HogCellHistograms(const Image& image, int cells_x, int cells_y,
                           int cell_size) {
    const Image grey = ToGrayscale(image);
    FloatVec cells(AsIndex(cells_x) * cells_y * kHogBins, 0.0f);
    const auto at = [&grey](int x, int y) {
        return AsFloat(grey.pixels[AsIndex(y) * grey.width + x]);
    };

    for (int y = 1; y + 1 < grey.height; ++y) {
        for (int x = 1; x + 1 < grey.width; ++x) {
            const float gx = at(x + 1, y) - at(x - 1, y);
            const float gy = at(x, y + 1) - at(x, y - 1);

            const float magnitude = std::sqrt(gx * gx + gy * gy);
            if (magnitude <= 0.0f) {
                continue;
            }

            float angle = std::atan2(gy, gx) * 180.0f / AsFloat(std::numbers::pi);
            if (angle < 0.0f) {
                angle += 180.0f;
            }
            if (angle >= 180.0f) {
                angle = 0.0f;
            }

            const int cell_x = std::min(x / cell_size, cells_x - 1);
            const int cell_y = std::min(y / cell_size, cells_y - 1);
            const int bin =
                std::min(static_cast<int>(angle / (180.0f / kHogBins)), kHogBins - 1);

            cells[(AsIndex(cell_y) * cells_x + cell_x) * kHogBins + bin] +=
                magnitude;
        }
    }
    return cells;
}

const FeatureKind kAllFeatureKinds[4] = {FeatureKind::kRawPixels, FeatureKind::kHog,
                                         FeatureKind::kColorHistogram, FeatureKind::kPca};

const char* FeatureKindName(FeatureKind kind) {
    switch (kind) {
        case FeatureKind::kRawPixels:
            return "Raw pixels";
        case FeatureKind::kHog:
            return "HOG";
        case FeatureKind::kColorHistogram:
            return "Colour histogram";
        case FeatureKind::kPca:
            return "PCA";
    }
    return "Unknown";
}

std::unique_ptr<FeatureExtractor> MakeExtractor(FeatureKind kind, const PreprocessSpec& spec,
                                                int hog_cell_size) {
    switch (kind) {
        case FeatureKind::kHog:
            return std::make_unique<HogExtractor>(spec, hog_cell_size);
        case FeatureKind::kColorHistogram:
            return std::make_unique<ColorHistogramExtractor>(spec);
        case FeatureKind::kPca:
            return std::make_unique<PcaExtractor>(spec, PcaParams{});
        case FeatureKind::kRawPixels:
            break;
    }
    return std::make_unique<RawPixelExtractor>(spec);
}

FeatureMatrix ExtractAll(const Dataset& dataset, const FeatureExtractor& extractor,
                         int thread_count) {
    FeatureMatrix matrix;
    matrix.rows = dataset.samples.size();
    matrix.columns = extractor.OutputSize();
    matrix.data.resize(matrix.rows * matrix.columns, 0.0f);
    matrix.labels.resize(dataset.samples.size());

    ParallelFor(
        dataset.samples.size(),
        [&](Index i) {
            const FloatVec features = extractor.Transform(dataset.samples[i].image);
            const Index count = std::min(features.size(), matrix.columns);
            std::copy_n(features.begin(), count, matrix.data.begin() + i * matrix.columns);
            matrix.labels[i] = dataset.samples[i].label;
        },
        thread_count);

    return matrix;
}

}
