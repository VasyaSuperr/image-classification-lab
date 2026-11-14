#pragma once

#include "dataset_panel.h"
#include "texture.h"
#include "training_panel.h"

#include <memory>
#include <vector>

namespace gui {

// Everything there is to say about the last experiment: the per-class breakdown,
// the confusion matrix, the images it got wrong, and what a linear model learned.
class AnalysisPanel {
public:
    AnalysisPanel(const DatasetPanel& dataset_panel, const TrainingPanel& training_panel)
        : dataset_(dataset_panel), training_(training_panel) {}

    void Draw();

private:
    void DrawPerClass();
    void DrawConfusion();
    void DrawMistakes();
    void DrawWeights();
    void RebuildMistakeTextures();
    void RebuildWeightTextures();

    const DatasetPanel& dataset_;
    const TrainingPanel& training_;

    std::vector<std::unique_ptr<Texture>> mistake_textures_;
    std::vector<std::size_t> mistake_indices_;
    const void* mistakes_built_for_ = nullptr;
    int mistakes_shown_for_ = 0;

    std::vector<std::unique_ptr<Texture>> weight_textures_;
    const void* weights_built_for_ = nullptr;

    int max_shown_ = 24;
    int thumbnail_ = 64;
};

}  // namespace gui
