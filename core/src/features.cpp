// Raw pixels, HOG and colour histogram.
#include "ic/features.h"

#include "ic/parallel.h"
#include "ic/pca.h"
#include "ic/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace ic {
namespace {
// brightness / 255, pixel after pixel
class RawPixelExtractor : public FeatureExtractor {
public:
    explicit RawPixelExtractor(const PreprocessSpec& spec)
        : output_size_(static_cast<std::size_t>(spec.FeatureCount())) {}

    std::vector<float> Transform(const Image& image) const override {
        std::vector<float> features(output_size_, 0.0f);
        const std::size_t count = std::min(output_size_, image.pixels.size());
        for (std::size_t i = 0; i < count; ++i) {
            features[i] = static_cast<float>(image.pixels[i]) / 255.0f;
        }
        return features;
    }

    std::size_t OutputSize() const override { return output_size_; }
    std::string Name() const override { return "Raw pixels"; }

private:
    std::size_t output_size_;
};

// cell histograms normalised over 2x2 blocks
class HogExtractor : public FeatureExtractor {
public:
    explicit HogExtractor(const PreprocessSpec& spec) {
        cells_x_ = std::max(1, spec.size / kCellSize);
        cells_y_ = cells_x_;
        blocks_x_ = std::max(1, cells_x_ - 1);
        blocks_y_ = std::max(1, cells_y_ - 1);
        output_size_ = static_cast<std::size_t>(blocks_x_) * blocks_y_ * 4 * kBins;
    }

    std::vector<float> Transform(const Image& image) const override {
        const std::vector<float> cells = HogCellHistograms(image, cells_x_, cells_y_);

        std::vector<float> features;
        features.reserve(output_size_);

        for (int by = 0; by < blocks_y_; ++by) {
            for (int bx = 0; bx < blocks_x_; ++bx) {
                std::array<float, 4 * kBins> block{};
                std::size_t offset = 0;

                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const int cx = std::min(bx + dx, cells_x_ - 1);
                        const int cy = std::min(by + dy, cells_y_ - 1);
                        const std::size_t base =
                            (static_cast<std::size_t>(cy) * cells_x_ + cx) * kBins;
                        for (int b = 0; b < kBins; ++b) {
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

    std::size_t OutputSize() const override { return output_size_; }
    std::string Name() const override { return "HOG"; }

private:
    static constexpr int kCellSize = kHogCellSize;
    static constexpr int kBins = kHogBins;

    int cells_x_ = 0;
    int cells_y_ = 0;
    int blocks_x_ = 0;
    int blocks_y_ = 0;
    std::size_t output_size_ = 0;
};

// share of pixels in each of 32 brightness ranges, per channel
class ColorHistogramExtractor : public FeatureExtractor {
public:
    explicit ColorHistogramExtractor(const PreprocessSpec& spec)
        : channels_(spec.Channels()),
          output_size_(static_cast<std::size_t>(spec.Channels()) * kBins) {}

    std::vector<float> Transform(const Image& image) const override {
        std::vector<float> features(output_size_, 0.0f);
        if (image.Empty()) {
            return features;
        }

        const std::size_t pixel_count = static_cast<std::size_t>(image.width) * image.height;

        for (std::size_t i = 0; i < pixel_count; ++i) {
            for (int c = 0; c < channels_ && c < image.channels; ++c) {
                const std::uint8_t value = image.pixels[i * image.channels + c];
                const int bin = std::min(value * kBins / 256, kBins - 1);
                features[static_cast<std::size_t>(c) * kBins + bin] += 1.0f;
            }
        }

        for (float& value : features) {
            value /= static_cast<float>(pixel_count);
        }
        return features;
    }

    std::size_t OutputSize() const override { return output_size_; }
    std::string Name() const override { return "Colour histogram"; }

private:
    static constexpr int kBins = 32;

    int channels_ = 3;
    std::size_t output_size_ = 0;
};

}

// gradient direction in 9 bins, weighted by gradient strength
std::vector<float> HogCellHistograms(const Image& image, int cells_x, int cells_y) {
    const Image grey = ToGrayscale(image);
    std::vector<float> cells(static_cast<std::size_t>(cells_x) * cells_y * kHogBins, 0.0f);
    const auto at = [&grey](int x, int y) {
        return static_cast<float>(grey.pixels[static_cast<std::size_t>(y) * grey.width + x]);
    };

    for (int y = 1; y + 1 < grey.height; ++y) {
        for (int x = 1; x + 1 < grey.width; ++x) {
            const float gx = at(x + 1, y) - at(x - 1, y);
            const float gy = at(x, y + 1) - at(x, y - 1);

            const float magnitude = std::sqrt(gx * gx + gy * gy);
            if (magnitude <= 0.0f) {
                continue;
            }

            float angle = std::atan2(gy, gx) * 180.0f / static_cast<float>(std::numbers::pi);
            if (angle < 0.0f) {
                angle += 180.0f;
            }
            if (angle >= 180.0f) {
                angle = 0.0f;
            }

            const int cell_x = std::min(x / kHogCellSize, cells_x - 1);
            const int cell_y = std::min(y / kHogCellSize, cells_y - 1);
            const int bin =
                std::min(static_cast<int>(angle / (180.0f / kHogBins)), kHogBins - 1);

            cells[(static_cast<std::size_t>(cell_y) * cells_x + cell_x) * kHogBins + bin] +=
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

std::unique_ptr<FeatureExtractor> MakeExtractor(FeatureKind kind, const PreprocessSpec& spec) {
    switch (kind) {
        case FeatureKind::kHog:
            return std::make_unique<HogExtractor>(spec);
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
        [&](std::size_t i) {
            const std::vector<float> features = extractor.Transform(dataset.samples[i].image);
            const std::size_t count = std::min(features.size(), matrix.columns);
            std::copy_n(features.begin(), count, matrix.data.begin() + i * matrix.columns);
            matrix.labels[i] = dataset.samples[i].label;
        },
        thread_count);

    return matrix;
}

}
