// Drawing learned weights as pictures.
#pragma once

#include "ic/classifier.h"
#include "ic/dataset.h"
#include "ic/image.h"

#include <vector>

namespace ic {
bool HasClassWeights(const Classifier& classifier);

std::vector<float> ClassWeights(const Classifier& classifier, std::size_t class_index);

std::vector<float> PixelSpread(const Dataset& dataset);

// red pulls towards the class, blue pushes away
Image WeightsToHeatmap(const std::vector<float>& weights, int size, int channels);

}
