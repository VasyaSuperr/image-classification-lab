#pragma once

#include "texture.h"

#include "ic/dataset.h"
#include "ic/dataset_cache.h"
#include "ic/dataset_formats.h"

#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace gui {

// Loads a dataset from a folder tree and reports what came back: class counts,
// what was skipped, what the source images looked like before preprocessing.
class DatasetPanel {
public:
    void Draw();
    void Load(const std::filesystem::path& root);
    void TriggerOpen() { open_requested_ = true; }
    // Command-line counterparts of the Per class slider and the Greyscale box, so a
    // demo shortcut opens a dataset already cut to a size that trains in seconds.
    void SetMaxPerClass(int limit) { max_per_class_ = limit; }
    void SetGrayscale(bool grayscale) { spec_.grayscale = grayscale; }

    const ic::Dataset& GetDataset() const { return dataset_; }
    // The settings the images in memory were prepared with, not the ones on screen:
    // training with a size or channel count the images do not have reads each picture
    // with the wrong row length, which turns digits into stripes.
    const ic::PreprocessSpec& Spec() const { return loaded_spec_; }
    const ic::DatasetStats& Stats() const { return stats_; }
    ic::DatasetFormat Format() const { return format_; }
    std::string DatasetName() const { return root_.filename().string(); }

private:
    void DrawControls();
    void DrawPreprocessing();
    void DrawClassTable();
    void DrawSummary();
    void StartLoad();
    void CollectFinishedLoad();
    void RebuildPreviews();

    ic::PreprocessSpec spec_;         // as set on screen
    ic::PreprocessSpec loaded_spec_;  // what dataset_ was prepared with
    ic::PreprocessSpec pending_spec_;
    bool reload_queued_ = false;  // settings changed while a load was running
    ic::Dataset dataset_;
    ic::DatasetStats stats_;
    ic::DatasetFormat format_ = ic::DatasetFormat::kUnknown;

    std::filesystem::path root_;
    std::string error_;
    std::vector<std::string> skipped_;

    std::future<ic::DatasetLoadResult> pending_;
    bool loading_ = false;
    bool open_requested_ = false;
    bool cache_hit_ = false;
    bool use_cache_ = true;

    std::vector<std::unique_ptr<Texture>> previews_;

    int size_index_ = 2;
    int max_per_class_ = 0;
};

}  // namespace gui
