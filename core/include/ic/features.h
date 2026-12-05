// Turning an image into a vector of numbers.
#pragma once

#include "ic/dataset.h"
#include "ic/image.h"

#include <cstddef>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace ic {
// one row per image
struct FeatureMatrix {
    std::vector<float> data;
    std::size_t rows = 0;
    std::size_t columns = 0;
    std::vector<int> labels;

    const float* Row(std::size_t index) const { return data.data() + index * columns; }
    bool Empty() const { return rows == 0 || columns == 0; }
};

enum class FeatureKind {
    kRawPixels,
    kHog,
    kColorHistogram,
    kPca,
};

extern const FeatureKind kAllFeatureKinds[4];

// raw pixels, HOG, colour histogram and PCA implement this
class FeatureExtractor {
public:
    virtual ~FeatureExtractor() = default;

    // true for PCA; it is fitted on training rows only
    virtual bool RequiresFit() const { return false; }
    virtual void Fit(const Dataset& dataset, const std::vector<std::size_t>& rows) {
        (void)dataset;
        (void)rows;
    }

    virtual void Serialise(std::ostream& out) const { (void)out; }
    virtual bool Deserialise(std::istream& in) {
        (void)in;
        return true;
    }

    virtual std::vector<float> Transform(const Image& image) const = 0;
    virtual std::size_t OutputSize() const = 0;
    virtual std::string Name() const = 0;
};



const char* FeatureKindName(FeatureKind kind);

// HOG: 8x8 pixel cells by default, 9 direction bins
constexpr int kHogCellSize = 8;
constexpr int kHogBins = 9;
// edge directions counted per cell; edge pixels go to the last cell
std::vector<float> HogCellHistograms(const Image& image, int cells_x, int cells_y,
                                     int cell_size = kHogCellSize);

// hog_cell_size is used by HOG only
std::unique_ptr<FeatureExtractor> MakeExtractor(FeatureKind kind, const PreprocessSpec& spec,
                                                int hog_cell_size = kHogCellSize);

// the whole dataset, in parallel
FeatureMatrix ExtractAll(const Dataset& dataset, const FeatureExtractor& extractor,
                         int thread_count = 1);

}
