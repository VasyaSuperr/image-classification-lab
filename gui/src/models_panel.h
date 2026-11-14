#pragma once

#include "training_panel.h"

#include "ic/model_io.h"

#include <filesystem>
#include <string>
#include <vector>

namespace gui {

// Saved model browser: save the model from the last experiment, load one back,
// or delete one.
class ModelsPanel {
public:
    ModelsPanel(const DatasetPanel& dataset_panel, const TrainingPanel& training_panel,
                ActiveModel& active_model);

    void Draw();

private:
    void Refresh();
    void SaveCurrent();
    void LoadSelected(const ic::SavedModel& model);
    void DeleteSelected(const ic::SavedModel& model);

    const DatasetPanel& dataset_;
    const TrainingPanel& training_;
    ActiveModel& active_;

    std::filesystem::path directory_;
    std::vector<ic::SavedModel> models_;
    bool listed_ = false;

    char name_buffer_[96] = {};
    std::string status_;
    std::string error_;
    std::string warning_;

    // Set when the loaded model is used to classify the image in the image panel.
    ic::ModelManifest loaded_manifest_;
    std::shared_ptr<ic::Classifier> loaded_model_;
};

}  // namespace gui
