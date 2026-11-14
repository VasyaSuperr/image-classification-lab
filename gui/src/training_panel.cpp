#include "training_panel.h"

#include "file_dialog.h"
#include "help.h"
#include "icons.h"
#include "log.h"

#include "ic/gpu.h"
#include "ic/parallel.h"

#include "imgui.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <fstream>

namespace gui {
namespace {

constexpr ic::DistanceMetric kMetrics[] = {
    ic::DistanceMetric::kEuclidean,
    ic::DistanceMetric::kManhattan,
    ic::DistanceMetric::kCosine,
};

const ImVec4 kGood(0.29f, 0.87f, 0.50f, 1.0f);
const ImVec4 kWarn(0.98f, 0.75f, 0.14f, 1.0f);
const ImVec4 kBad(0.97f, 0.44f, 0.44f, 1.0f);
const ImVec4 kCyan(0.13f, 0.83f, 0.93f, 1.0f);

Icon IconForClassifier(ic::ClassifierKind kind) {
    switch (kind) {
        case ic::ClassifierKind::kKnn:
        case ic::ClassifierKind::kNearestCentroid:
            return Icon::kTarget;
        case ic::ClassifierKind::kNaiveBayes:
            return Icon::kScale;
        case ic::ClassifierKind::kSoftmax:
        case ic::ClassifierKind::kSvm:
            return Icon::kChart;
        case ic::ClassifierKind::kDecisionTree:
        case ic::ClassifierKind::kRandomForest:
            return Icon::kLayers;
        case ic::ClassifierKind::kMlp:
        case ic::ClassifierKind::kCnn:
            return Icon::kBrain;
    }
    return Icon::kBrain;
}

Icon IconForFeature(ic::FeatureKind kind) {
    switch (kind) {
        case ic::FeatureKind::kRawPixels:
            return Icon::kImage;
        case ic::FeatureKind::kHog:
            return Icon::kPuzzle;
        case ic::FeatureKind::kColorHistogram:
            return Icon::kChart;
        case ic::FeatureKind::kPca:
            return Icon::kLayers;
    }
    return Icon::kPuzzle;
}

ic::TrainingContext MakeContext(const std::shared_ptr<LiveTrainingState>& live) {
    ic::TrainingContext context;
    context.cancelled = &live->cancel;
    context.progress = &live->progress;
    context.on_epoch = [live](const ic::EpochUpdate& update) {
        std::lock_guard<std::mutex> guard(live->mutex);
        // Every fold trains a fresh model, so its curve starts over. Appending them
        // drew a saw of five restarts that reads like training diverging.
        if (update.epoch <= 1) {
            live->loss.clear();
            live->accuracy.clear();
            live->fold.fetch_add(1);
        }
        live->loss.push_back(update.loss);
        live->accuracy.push_back(update.train_accuracy);
        live->epoch.store(update.epoch);
        live->total_epochs.store(update.total_epochs);
    };
    return context;
}

void MetricTile(Icon icon, const char* label, const char* value, const ImVec4& colour,
                const char* detail) {
    ImGui::BeginGroup();
    IconText(icon, label, ImGui::GetColorU32(ImGuiCol_TextDisabled));
    ImGui::PushStyleColor(ImGuiCol_Text, colour);
    ImGui::TextUnformatted(value);
    ImGui::PopStyleColor();
    if (detail != nullptr) {
        ImGui::TextDisabled("%s", detail);
    }
    ImGui::EndGroup();
}

}  // namespace

TrainingPanel::TrainingPanel(const DatasetPanel& dataset_panel, ActiveModel& active_model)
    : dataset_(dataset_panel), active_(active_model) {
    spec_.thread_count = ic::HardwareThreadCount();
}

bool TrainingPanel::CurrentClassifierIsIterative() const {
    switch (spec_.classifier_kind) {
        case ic::ClassifierKind::kSoftmax:
        case ic::ClassifierKind::kMlp:
        case ic::ClassifierKind::kSvm:
        case ic::ClassifierKind::kRandomForest:
        case ic::ClassifierKind::kCnn:
            return true;
        default:
            return false;
    }
}

void TrainingPanel::OnParameterChanged() {
    // Iterative models cost seconds to refit, so a slider drag must not queue a retrain
    // on every frame; those wait for the button.
    if (live_update_ && has_result_ && !CurrentClassifierIsIterative()) {
        RunSingle();
    }
}

ic::ExperimentSpec TrainingPanel::BuildSpec() const {
    ic::ExperimentSpec spec = spec_;
    spec.fold_count = use_cross_validation_ ? fold_count_ : 0;
    spec.augment.seed = spec_.seed;
    spec.mlp.hidden_layers.clear();
    if (hidden_first_ > 0) {
        spec.mlp.hidden_layers.push_back(hidden_first_);
    }
    if (hidden_second_ > 0) {
        spec.mlp.hidden_layers.push_back(hidden_second_);
    }
    return spec;
}

namespace {

// The parameters of the chosen classifier in a few words, so two runs of the same model
// in the history can be told apart.
std::string SettingsSummary(const ic::ExperimentSpec& spec) {
    char text[160];
    switch (spec.classifier_kind) {
        case ic::ClassifierKind::kKnn:
            std::snprintf(text, sizeof(text), "k=%d, %s%s", spec.knn.k, ic::DistanceMetricName(spec.knn.metric),
                          spec.knn.distance_weighted ? ", weighted" : "");
            break;
        case ic::ClassifierKind::kNearestCentroid:
            std::snprintf(text, sizeof(text), "%s", ic::DistanceMetricName(spec.centroid.metric));
            break;
        case ic::ClassifierKind::kNaiveBayes:
            std::snprintf(text, sizeof(text), "smoothing %g", spec.naive_bayes.variance_smoothing);
            break;
        case ic::ClassifierKind::kSoftmax:
            std::snprintf(text, sizeof(text), "lr %g, %d epochs", spec.softmax.learning_rate, spec.softmax.epochs);
            break;
        case ic::ClassifierKind::kSvm:
            std::snprintf(text, sizeof(text), "C %g, lr %g, %d epochs", spec.svm.c, spec.svm.learning_rate, spec.svm.epochs);
            break;
        case ic::ClassifierKind::kDecisionTree:
            std::snprintf(text, sizeof(text), "depth %d, %s", spec.tree.max_depth, ic::SplitCriterionName(spec.tree.criterion));
            break;
        case ic::ClassifierKind::kRandomForest:
            std::snprintf(text, sizeof(text), "%d trees, depth %d", spec.forest.tree_count, spec.forest.tree.max_depth);
            break;
        case ic::ClassifierKind::kMlp: {
            std::string layers;
            for (int units : spec.mlp.hidden_layers) {
                layers += (layers.empty() ? "" : "/") + std::to_string(units);
            }
            std::snprintf(text, sizeof(text), "hidden %s, lr %g, %d epochs", layers.empty() ? "none" : layers.c_str(),
                          spec.mlp.learning_rate, spec.mlp.epochs);
            break;
        }
        case ic::ClassifierKind::kCnn:
            std::snprintf(text, sizeof(text), "%d/%d filters, hidden %d, lr %g, %d epochs", spec.cnn.filters_first,
                          spec.cnn.filters_second, spec.cnn.hidden, spec.cnn.learning_rate, spec.cnn.epochs);
            break;
    }
    std::string summary = text;
    summary += spec.fold_count > 1 ? ", " + std::to_string(spec.fold_count) + "-fold" : ", holdout";
    if (spec.augment.enabled) {
        summary += ", +" + std::to_string(spec.augment.copies) + " aug";
    }
    return summary;
}

}  // namespace

void TrainingPanel::RunSingle() {
    if (dataset_.GetDataset().Empty()) {
        Log::Instance().Warn("run", "no dataset loaded");
        return;
    }
    if (running_) {
        rerun_queued_ = true;
        return;
    }

    result_caption_ = std::string(ic::ClassifierKindName(spec_.classifier_kind)) + " on " +
                      ic::FeatureKindName(spec_.feature_kind);

    const ic::ExperimentSpec spec = BuildSpec();
    const ic::Dataset dataset = dataset_.GetDataset();
    const ic::PreprocessSpec preprocess = dataset_.Spec();

    live_ = std::make_shared<LiveTrainingState>();
    live_->fold_count = spec.fold_count > 1 ? spec.fold_count : 0;
    const ic::TrainingContext context = MakeContext(live_);

    running_ = true;
    benchmark_.clear();
    run_counter_ += 1;

    Log::Instance().Info("fit", result_caption_ +
                                    (spec.fold_count > 1
                                         ? " · " + std::to_string(spec.fold_count) + "-fold"
                                         : " · holdout"));

    history_.insert(history_.begin(),
                    HistoryEntry{run_counter_, ic::FeatureKindName(spec_.feature_kind),
                                 ic::ClassifierKindName(spec_.classifier_kind), SettingsSummary(spec), 0.0f, 0.0});
    if (history_.size() > 40) {
        history_.pop_back();
    }

    pending_single_ = std::async(std::launch::async, [dataset, preprocess, spec, context] {
        return ic::RunExperiment(dataset, preprocess, spec, context);
    });
}

void TrainingPanel::RunBenchmark() {
    if (dataset_.GetDataset().Empty() || running_) {
        return;
    }

    const ic::ExperimentSpec spec = BuildSpec();
    const ic::Dataset dataset = dataset_.GetDataset();
    const ic::PreprocessSpec preprocess = dataset_.Spec();

    live_ = std::make_shared<LiveTrainingState>();
    std::shared_ptr<LiveTrainingState> live = live_;

    ic::TrainingContext context;
    context.cancelled = &live->cancel;
    context.progress = &live->progress;

    running_ = true;
    benchmarking_ = true;
    has_result_ = false;

    Log::Instance().Info("bench", "every classifier on every representation");

    pending_benchmark_ = std::async(std::launch::async, [dataset, preprocess, spec, context] {
        return ic::RunBenchmark(dataset, preprocess, spec, context);
    });
}

void TrainingPanel::TriggerStop() {
    if (live_) {
        live_->cancel.store(true);
        Log::Instance().Warn("stop", "cancellation requested");
    }
}

void TrainingPanel::Select(ic::FeatureKind features, ic::ClassifierKind classifier) {
    spec_.feature_kind = features;
    spec_.classifier_kind = classifier;
    // Not run straight away: the choice may be a CNN that trains for minutes, and the
    // user should see what was set before paying for it.
    Log::Instance().Info("select", std::string(ic::FeatureKindName(features)) + " + " +
                                       ic::ClassifierKindName(classifier) + ", press Run");
}

void TrainingPanel::ApplyParameters(const ic::ExperimentSpec& tuned) {
    spec_.feature_kind = tuned.feature_kind;
    spec_.classifier_kind = tuned.classifier_kind;
    switch (tuned.classifier_kind) {
        case ic::ClassifierKind::kKnn:
            spec_.knn = tuned.knn;
            break;
        case ic::ClassifierKind::kNearestCentroid:
            spec_.centroid = tuned.centroid;
            break;
        case ic::ClassifierKind::kNaiveBayes:
            spec_.naive_bayes = tuned.naive_bayes;
            break;
        case ic::ClassifierKind::kSoftmax:
            spec_.softmax = tuned.softmax;
            break;
        case ic::ClassifierKind::kSvm:
            spec_.svm = tuned.svm;
            break;
        case ic::ClassifierKind::kDecisionTree:
            spec_.tree = tuned.tree;
            break;
        case ic::ClassifierKind::kRandomForest:
            spec_.forest = tuned.forest;
            break;
        case ic::ClassifierKind::kMlp:
            spec_.mlp = tuned.mlp;
            // The panel keeps the layer sizes in its own two fields and rebuilds the
            // list from them on every run, so they are what has to change.
            hidden_first_ = tuned.mlp.hidden_layers.size() > 0 ? tuned.mlp.hidden_layers[0] : 0;
            hidden_second_ = tuned.mlp.hidden_layers.size() > 1 ? tuned.mlp.hidden_layers[1] : 0;
            break;
        case ic::ClassifierKind::kCnn:
            spec_.cnn = tuned.cnn;
            break;
    }
    // With Live on, a fast model is measured again at once, as when a slider moves;
    // otherwise the result on screen would belong to the old parameters.
    if (live_update_ && has_result_ && !CurrentClassifierIsIterative()) {
        Log::Instance().Ok("tune", "parameters applied, measuring them");
        RunSingle();
    } else {
        Log::Instance().Ok("tune", "parameters applied, press Run to measure them");
    }
}

void TrainingPanel::CollectFinished() {
    if (export_requested_) {
        export_requested_ = false;
        ExportCsv();
    }

    if (!running_) {
        return;
    }

    if (pending_single_.valid() &&
        pending_single_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        result_ = pending_single_.get();
        has_result_ = true;
        running_ = false;

        if (result_.Ok()) {
            last_wall_ms_ = result_.fit_milliseconds + result_.predict_milliseconds;
            if (!history_.empty()) {
                history_.front().accuracy = result_.evaluation.accuracy;
                history_.front().wall_ms = last_wall_ms_;
            }

            char message[160];
            std::snprintf(message, sizeof(message), "%s · %.1f%% · %zu mistakes",
                          result_caption_.c_str(), result_.evaluation.accuracy * 100.0f,
                          result_.mistakes.size());
            Log::Instance().Ok("done", message);

            if (result_.model && result_.extractor) {
                active_.Set(result_.model, result_.extractor, dataset_.Spec(),
                            dataset_.GetDataset().class_names, result_caption_);
            }
        } else if (live_->cancel.load()) {
            // Stopping is something the user asked for, so it must not raise the
            // error count the way a genuine failure does.
            Log::Instance().Warn("stop", "run stopped before it finished");
        } else {
            Log::Instance().Error("fail", result_.error);
        }
    } else if (pending_benchmark_.valid() &&
               pending_benchmark_.wait_for(std::chrono::seconds(0)) ==
                   std::future_status::ready) {
        benchmark_ = pending_benchmark_.get();
        running_ = false;
        benchmarking_ = false;
        benchmark_stopped_ = live_ && live_->cancel.load();
        if (benchmark_stopped_) {
            Log::Instance().Warn("stop", "benchmark stopped after " + std::to_string(benchmark_.size()) + " combinations");
        } else {
            Log::Instance().Ok("bench", std::to_string(benchmark_.size()) + " combinations done");
        }
    }

    if (!running_ && rerun_queued_) {
        rerun_queued_ = false;
        RunSingle();
    }
}

void TrainingPanel::ExportCsv() {
    const auto path = SaveCsvDialog();
    if (!path) {
        return;
    }

    std::ofstream file(*path);
    if (!benchmark_.empty()) {
        file << ic::BenchmarkToCsv(benchmark_);
    } else if (has_result_ && result_.Ok()) {
        file << ic::ToCsv(result_.evaluation, dataset_.GetDataset().class_names);
    }
    Log::Instance().Ok("export", path->filename().string());
}

void TrainingPanel::Draw() {
    CollectFinished();

    if (!ImGui::Begin(AppShell::kTraining)) {
        ImGui::End();
        return;
    }

    DrawSelectors();
    ImGui::Separator();
    DrawParameters();
    ImGui::Separator();
    // While a model trains the live curves are the news; once it finishes the numbers
    // are, and they go first so a short panel (a projector) shows them without
    // scrolling past the curves.
    if (running_) {
        DrawProgress();
        DrawHeadline();
    } else {
        DrawHeadline();
        DrawProgress();
    }
    DrawRunHistory();

    ImGui::End();
}

void TrainingPanel::DrawSelectors() {
    const float width = std::max(140.0f, ImGui::GetContentRegionAvail().x * 0.46f);

    ImGui::SetNextItemWidth(width);
    if (ImGui::BeginCombo("##features", ic::FeatureKindName(spec_.feature_kind))) {
        for (ic::FeatureKind kind : ic::kAllFeatureKinds) {
            if (ImGui::Selectable(ic::FeatureKindName(kind), spec_.feature_kind == kind)) {
                spec_.feature_kind = kind;
                OnParameterChanged();
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    IconText(IconForFeature(spec_.feature_kind), "Features",
             ImGui::GetColorU32(ImGuiCol_TextDisabled));
    const ic::FeatureInfo& feature_info = ic::Describe(spec_.feature_kind);
    HelpMarker(ic::FeatureKindName(spec_.feature_kind), feature_info.idea, feature_info.when);

    ImGui::SetNextItemWidth(width);
    if (ImGui::BeginCombo("##classifier", ic::ClassifierKindName(spec_.classifier_kind),
                          ImGuiComboFlags_HeightLargest)) {
        for (ic::ClassifierKind kind : ic::kAllClassifierKinds) {
            if (ImGui::Selectable(ic::ClassifierKindName(kind),
                                  spec_.classifier_kind == kind)) {
                spec_.classifier_kind = kind;
                OnParameterChanged();
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    IconText(IconForClassifier(spec_.classifier_kind), "Classifier",
             ImGui::GetColorU32(ImGuiCol_TextDisabled));
    const ic::ClassifierInfo& classifier_info = ic::Describe(spec_.classifier_kind);
    HelpMarker(ic::ClassifierKindName(spec_.classifier_kind), classifier_info.idea,
               classifier_info.training);
    ImGui::SameLine();
    // The tooltip is a summary; the panel has strengths, weaknesses and every parameter.
    if (IconSmallButton(Icon::kInfo, "About")) {
        ImGui::SetWindowFocus(AppShell::kReference);
    }

    if (spec_.classifier_kind == ic::ClassifierKind::kCnn &&
        spec_.feature_kind != ic::FeatureKind::kRawPixels) {
        ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
        IconText(Icon::kWarning, "CNN always runs on raw pixels");
        ImGui::PopStyleColor();
    }
}

void TrainingPanel::DrawKnnParameters() {
    ImGui::TextDisabled("Applies without retraining.");
    ImGui::SetNextItemWidth(170.0f);
    if (ImGui::SliderInt("Neighbours (k)", &spec_.knn.k, 1, 25)) {
        OnParameterChanged();
    }
    HelpMarker("knn.k");
    ImGui::SetNextItemWidth(170.0f);
    if (ImGui::BeginCombo("Distance", ic::DistanceMetricName(spec_.knn.metric))) {
        for (ic::DistanceMetric metric : kMetrics) {
            if (ImGui::Selectable(ic::DistanceMetricName(metric), spec_.knn.metric == metric)) {
                spec_.knn.metric = metric;
                OnParameterChanged();
            }
        }
        ImGui::EndCombo();
    }
    HelpMarker("knn.metric");
    if (ImGui::Checkbox("Weight votes by distance", &spec_.knn.distance_weighted)) {
        OnParameterChanged();
    }
    HelpMarker("knn.weighted");
}

void TrainingPanel::DrawCentroidParameters() {
    ImGui::SetNextItemWidth(170.0f);
    if (ImGui::BeginCombo("Distance", ic::DistanceMetricName(spec_.centroid.metric))) {
        for (ic::DistanceMetric metric : kMetrics) {
            if (ImGui::Selectable(ic::DistanceMetricName(metric),
                                  spec_.centroid.metric == metric)) {
                spec_.centroid.metric = metric;
                OnParameterChanged();
            }
        }
        ImGui::EndCombo();
    }
    HelpMarker("centroid.metric");
}

void TrainingPanel::DrawNaiveBayesParameters() {
    ImGui::SetNextItemWidth(170.0f);
    if (ImGui::SliderFloat("Variance smoothing", &spec_.naive_bayes.variance_smoothing, 1e-5f,
                           1.0f, "%.5f", ImGuiSliderFlags_Logarithmic)) {
        OnParameterChanged();
    }
    HelpMarker("nb.smoothing");
}

void TrainingPanel::DrawSoftmaxParameters() {
    ImGui::TextDisabled("Press Run to apply.");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderFloat("Learning rate", &spec_.softmax.learning_rate, 0.05f, 20.0f, "%.2f",
                       ImGuiSliderFlags_Logarithmic);
    HelpMarker("softmax.lr");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Epochs", &spec_.softmax.epochs, 5, 500);
    HelpMarker("softmax.epochs");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Batch size", &spec_.softmax.batch_size, 1, 128);
    HelpMarker("softmax.batch");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderFloat("L2", &spec_.softmax.l2, 0.0f, 0.1f, "%.5f",
                       ImGuiSliderFlags_Logarithmic);
    HelpMarker("softmax.l2");
}

void TrainingPanel::DrawMlpParameters() {
    ImGui::TextDisabled("Press Run to apply.");
    // Drag fields rather than sliders: at this width a slider's grab sits on top of
    // its own label and hides the number it is setting.
    ImGui::SetNextItemWidth(76.0f);
    ImGui::DragInt("##layer1", &hidden_first_, 1.0f, 0, 256, "L1 %d",
                   ImGuiSliderFlags_AlwaysClamp);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(76.0f);
    ImGui::DragInt("Hidden", &hidden_second_, 1.0f, 0, 256, "L2 %d",
                   ImGuiSliderFlags_AlwaysClamp);
    HelpMarker("mlp.hidden");

    const bool is_tanh = spec_.mlp.activation == ic::Activation::kTanh;
    ImGui::SetNextItemWidth(170.0f);
    if (ImGui::BeginCombo("Activation", ic::ActivationName(spec_.mlp.activation))) {
        if (ImGui::Selectable("ReLU", !is_tanh)) {
            spec_.mlp.activation = ic::Activation::kRelu;
        }
        if (ImGui::Selectable("tanh", is_tanh)) {
            spec_.mlp.activation = ic::Activation::kTanh;
        }
        ImGui::EndCombo();
    }
    HelpMarker("mlp.activation");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderFloat("Learning rate", &spec_.mlp.learning_rate, 0.001f, 1.0f, "%.3f",
                       ImGuiSliderFlags_Logarithmic);
    HelpMarker("mlp.lr");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Epochs", &spec_.mlp.epochs, 5, 500);
    HelpMarker("mlp.epochs");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Batch size", &spec_.mlp.batch_size, 1, 128);
    HelpMarker("mlp.batch");

    const int inputs = dataset_.Spec().FeatureCount();
    long long parameters = 0;
    int previous = inputs;
    for (int hidden : {hidden_first_, hidden_second_}) {
        if (hidden > 0) {
            parameters += static_cast<long long>(previous) * hidden + hidden;
            previous = hidden;
        }
    }
    const int classes =
        static_cast<int>(std::max<std::size_t>(dataset_.GetDataset().ClassCount(), 1));
    parameters += static_cast<long long>(previous) * classes + classes;
    ImGui::TextDisabled("%lld parameters · %.0f KB", parameters,
                        static_cast<double>(parameters) * sizeof(float) / 1024.0);
}

void TrainingPanel::DrawSvmParameters() {
    ImGui::TextDisabled("Press Run to apply.");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderFloat("C", &spec_.svm.c, 0.01f, 100.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    HelpMarker("svm.c");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderFloat("Learning rate", &spec_.svm.learning_rate, 0.001f, 2.0f, "%.3f",
                       ImGuiSliderFlags_Logarithmic);
    HelpMarker("svm.lr");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Epochs", &spec_.svm.epochs, 5, 500);
    HelpMarker("svm.epochs");
}

void TrainingPanel::DrawTreeParameters() {
    ImGui::SetNextItemWidth(170.0f);
    if (ImGui::SliderInt("Max depth", &spec_.tree.max_depth, 1, 30)) {
        OnParameterChanged();
    }
    HelpMarker("tree.depth");
    ImGui::SetNextItemWidth(170.0f);
    if (ImGui::SliderInt("Min samples in leaf", &spec_.tree.min_samples_leaf, 1, 50)) {
        OnParameterChanged();
    }
    HelpMarker("tree.leaf");
    ImGui::SetNextItemWidth(170.0f);
    if (ImGui::BeginCombo("Criterion", ic::SplitCriterionName(spec_.tree.criterion))) {
        if (ImGui::Selectable("Gini", spec_.tree.criterion == ic::SplitCriterion::kGini)) {
            spec_.tree.criterion = ic::SplitCriterion::kGini;
            OnParameterChanged();
        }
        if (ImGui::Selectable("Entropy",
                              spec_.tree.criterion == ic::SplitCriterion::kEntropy)) {
            spec_.tree.criterion = ic::SplitCriterion::kEntropy;
            OnParameterChanged();
        }
        ImGui::EndCombo();
    }
    HelpMarker("tree.criterion");
}

void TrainingPanel::DrawForestParameters() {
    ImGui::TextDisabled("Press Run to apply.");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Trees", &spec_.forest.tree_count, 1, 200);
    HelpMarker("forest.trees");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Max depth", &spec_.forest.tree.max_depth, 1, 30);
    HelpMarker("forest.depth");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Features per split", &spec_.forest.tree.features_per_split, 0, 128);
    HelpMarker("forest.features");
    if (spec_.forest.tree.features_per_split == 0) {
        ImGui::TextDisabled("0 means the square root of the feature count.");
    }
}

void TrainingPanel::DrawCnnParameters() {
    ImGui::TextDisabled("Runs on raw pixels whatever is selected above.");
    ImGui::SetNextItemWidth(76.0f);
    ImGui::DragInt("##f1", &spec_.cnn.filters_first, 0.2f, 1, 64, "F1 %d",
                   ImGuiSliderFlags_AlwaysClamp);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(76.0f);
    ImGui::DragInt("Filters", &spec_.cnn.filters_second, 0.2f, 1, 64, "F2 %d",
                   ImGuiSliderFlags_AlwaysClamp);
    HelpMarker("cnn.filters");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Kernel", &spec_.cnn.kernel, 3, 7);
    HelpMarker("cnn.kernel");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Hidden", &spec_.cnn.hidden, 0, 256, spec_.cnn.hidden == 0 ? "none" : "%d");
    HelpMarker("cnn.hidden");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderFloat("Learning rate", &spec_.cnn.learning_rate, 0.0001f, 0.5f, "%.4f",
                       ImGuiSliderFlags_Logarithmic);
    HelpMarker("cnn.lr");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderFloat("Momentum", &spec_.cnn.momentum, 0.0f, 0.99f, "%.2f");
    HelpMarker("cnn.momentum");
    ImGui::SetNextItemWidth(170.0f);
    ImGui::SliderInt("Epochs", &spec_.cnn.epochs, 1, 100);
    HelpMarker("cnn.epochs");
}

void TrainingPanel::DrawParameters() {
    switch (spec_.classifier_kind) {
        case ic::ClassifierKind::kKnn:
            DrawKnnParameters();
            break;
        case ic::ClassifierKind::kNearestCentroid:
            DrawCentroidParameters();
            break;
        case ic::ClassifierKind::kNaiveBayes:
            DrawNaiveBayesParameters();
            break;
        case ic::ClassifierKind::kSoftmax:
            DrawSoftmaxParameters();
            break;
        case ic::ClassifierKind::kSvm:
            DrawSvmParameters();
            break;
        case ic::ClassifierKind::kDecisionTree:
            DrawTreeParameters();
            break;
        case ic::ClassifierKind::kRandomForest:
            DrawForestParameters();
            break;
        case ic::ClassifierKind::kMlp:
            DrawMlpParameters();
            break;
        case ic::ClassifierKind::kCnn:
            DrawCnnParameters();
            break;
    }

    ImGui::Spacing();

    if (ImGui::Checkbox("Augment", &spec_.augment.enabled)) {
        OnParameterChanged();
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(104.0f);
    ImGui::BeginDisabled(!spec_.augment.enabled);
    if (ImGui::SliderInt("copies", &spec_.augment.copies, 1, 8)) {
        OnParameterChanged();
    }
    ImGui::EndDisabled();
    HelpMarker("run.augment");
    if (spec_.augment.enabled) {
        ImGui::TextDisabled("Applied to training rows of each fold only.");
    }

    if (ImGui::Checkbox("Cross-validate", &use_cross_validation_)) {
        OnParameterChanged();
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(92.0f);
    ImGui::BeginDisabled(!use_cross_validation_);
    if (ImGui::SliderInt("folds", &fold_count_, 2, 10)) {
        OnParameterChanged();
    }
    ImGui::EndDisabled();
    HelpMarker("run.cross_validation");

    if (!use_cross_validation_) {
        ImGui::SetNextItemWidth(170.0f);
        if (ImGui::SliderFloat("Test fraction", &spec_.test_fraction, 0.1f, 0.5f, "%.2f")) {
            OnParameterChanged();
        }
        HelpMarker("run.test_fraction");
    }

    int seed = static_cast<int>(spec_.seed);
    ImGui::SetNextItemWidth(86.0f);
    if (ImGui::InputInt("Seed", &seed, 0)) {
        spec_.seed = static_cast<std::uint32_t>(std::max(0, seed));
        OnParameterChanged();
    }
    HelpMarker("run.seed");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(104.0f);
    if (ImGui::SliderInt("Threads", &spec_.thread_count, 1, ic::HardwareThreadCount())) {
        OnParameterChanged();
    }
    HelpMarker("run.threads");
    ImGui::SameLine();
    ImGui::Checkbox("Live", &live_update_);
    HelpMarker("run.live");

    const ic::GpuInfo& gpu = ic::GpuStatus();
    if (gpu.available) {
        bool use_gpu = ic::GpuEnabled();
        if (ImGui::Checkbox("Use GPU", &use_gpu)) {
            ic::SetGpuEnabled(use_gpu);
            OnParameterChanged();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s, compute %d.%d, %d SMs\n"
                              "The switch is here so the same run can be timed both ways;"
                              " the answer is the same either way.",
                              gpu.name.c_str(), gpu.compute_major, gpu.compute_minor,
                              gpu.multiprocessors);
        }
        HelpMarker("run.gpu");
    } else {
        ImGui::BeginDisabled();
        bool off = false;
        ImGui::Checkbox("Use GPU", &off);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s", gpu.detail.c_str());
        }
    }
}

void TrainingPanel::DrawProgress() {
    if (!live_) {
        return;
    }

    std::vector<float> loss;
    std::vector<float> accuracy;
    {
        std::lock_guard<std::mutex> guard(live_->mutex);
        loss = live_->loss;
        accuracy = live_->accuracy;
    }

    if (running_) {
        const int epoch = live_->epoch.load();
        const int total = live_->total_epochs.load();

        char overlay[64] = {};
        if (total > 0 && live_->fold_count > 1) {
            std::snprintf(overlay, sizeof(overlay), "fold %d / %d  -  epoch %d / %d",
                          live_->fold.load(), live_->fold_count, epoch, total);
        } else if (total > 0) {
            std::snprintf(overlay, sizeof(overlay), "epoch %d / %d", epoch, total);
        } else {
            std::snprintf(overlay, sizeof(overlay), "%.0f%%", live_->progress.load() * 100.0f);
        }

        ImGui::ProgressBar(live_->progress.load(), ImVec2(-76.0f, 0.0f), overlay);
        ImGui::SameLine();
        if (IconSmallButton(Icon::kStop, "Stop")) {
            TriggerStop();
        }
    }

    if (loss.empty()) {
        return;
    }

    char overlay[64] = {};
    std::snprintf(overlay, sizeof(overlay), "loss %.4f", loss.back());
    ImGui::PlotLines("##loss", loss.data(), static_cast<int>(loss.size()), 0, overlay, FLT_MAX,
                     FLT_MAX, ImVec2(-1.0f, 58.0f));

    std::snprintf(overlay, sizeof(overlay), "train accuracy %.1f%%", accuracy.back() * 100.0f);
    ImGui::PushStyleColor(ImGuiCol_PlotLines, kGood);
    ImGui::PlotLines("##accuracy", accuracy.data(), static_cast<int>(accuracy.size()), 0,
                     overlay, 0.0f, 1.0f, ImVec2(-1.0f, 58.0f));
    ImGui::PopStyleColor();
}

void TrainingPanel::DrawHeadline() {
    if (!has_result_) {
        if (benchmarking_) {
            ImGui::TextDisabled("Benchmark in progress: every classifier on every representation...");
        } else if (benchmark_stopped_) {
            ImGui::TextDisabled("Benchmark stopped after %zu combinations: those are in the Benchmark panel.",
                                benchmark_.size());
        } else if (!benchmark_.empty()) {
            ImGui::TextDisabled("Benchmark finished: the results are in the Benchmark panel.");
        } else {
            ImGui::TextDisabled(running_ ? "First run in progress..."
                                         : "No experiment run yet. Press Run in the toolbar.");
        }
        return;
    }
    if (!result_.Ok()) {
        ImGui::PushStyleColor(ImGuiCol_Text, kBad);
        IconText(Icon::kXCircle, result_.error.c_str());
        ImGui::PopStyleColor();
        return;
    }

    ImGui::Spacing();
    ImGui::TextUnformatted(result_caption_.c_str());

    char value[32];
    char detail[72];

    std::snprintf(value, sizeof(value), "%.1f%%", result_.evaluation.accuracy * 100.0f);
    if (result_.CrossValidated()) {
        std::snprintf(detail, sizeof(detail), "+/- %.3f over %d folds", result_.accuracy_stddev,
                      result_.folds_run);
    } else {
        std::snprintf(detail, sizeof(detail), "%zu train / %zu test", result_.train_count,
                      result_.test_count);
    }
    MetricTile(Icon::kTarget, "Accuracy", value, kGood, detail);

    ImGui::SameLine(0.0f, 22.0f);
    std::snprintf(value, sizeof(value), "%.3f", result_.evaluation.MacroF1());
    MetricTile(Icon::kScale, "Macro F1", value, ImGui::GetStyleColorVec4(ImGuiCol_Text),
               nullptr);

    ImGui::SameLine(0.0f, 22.0f);
    std::snprintf(value, sizeof(value), "%.1f ms", result_.predict_milliseconds);
    std::snprintf(detail, sizeof(detail), "fit %.1f ms", result_.fit_milliseconds);
    MetricTile(Icon::kClock, "Predict", value, ImGui::GetStyleColorVec4(ImGuiCol_Text), detail);

    ImGui::SameLine(0.0f, 22.0f);
    std::snprintf(value, sizeof(value), "%.0f KB",
                  static_cast<double>(result_.model_bytes) / 1024.0);
    std::snprintf(detail, sizeof(detail), "%zu mistakes", result_.mistakes.size());
    MetricTile(Icon::kDatabase, "Model", value, ImGui::GetStyleColorVec4(ImGuiCol_Text), detail);
    ImGui::Spacing();
}

void TrainingPanel::DrawRunHistory() {
    if (history_.empty()) {
        return;
    }

    ImGui::Spacing();
    if (!ImGui::CollapsingHeader("Run history")) {
        return;
    }

    if (!ImGui::BeginTable("history", 5,
                           ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                               ImGuiTableFlags_SizingStretchProp)) {
        return;
    }

    ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed, 28.0f);
    ImGui::TableSetupColumn("Classifier");
    ImGui::TableSetupColumn("Features");
    ImGui::TableSetupColumn("Settings");
    ImGui::TableSetupColumn("Acc", ImGuiTableColumnFlags_WidthFixed, 54.0f);
    ImGui::TableHeadersRow();

    for (const HistoryEntry& entry : history_) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextDisabled("%d", entry.index);
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(entry.classifier.c_str());
        ImGui::TableSetColumnIndex(2);
        ImGui::TextDisabled("%s", entry.features.c_str());
        ImGui::TableSetColumnIndex(3);
        ImGui::TextDisabled("%s", entry.settings.c_str());
        ImGui::TableSetColumnIndex(4);
        if (entry.accuracy > 0.0f) {
            ImGui::Text("%.1f%%", entry.accuracy * 100.0f);
        } else {
            ImGui::TextDisabled("--");
        }
    }

    ImGui::EndTable();
}

void TrainingPanel::DrawBenchmarkPanel() {
    if (!ImGui::Begin(AppShell::kBenchmark)) {
        ImGui::End();
        return;
    }

    if (benchmark_.empty()) {
        ImGui::TextDisabled(benchmarking_ ? "Benchmark in progress: the table appears when every combination is done."
                                          : "Press Benchmark to run every classifier on every representation.");
        ImGui::End();
        return;
    }

    float best = 0.0f;
    for (const ic::BenchmarkRow& row : benchmark_) {
        if (row.result.Ok()) {
            best = std::max(best, row.result.evaluation.accuracy);
        }
    }

    ImGui::Text("%zu combinations", benchmark_.size());
    ImGui::SameLine();
    ImGui::TextDisabled("· best %.1f%%%s", best * 100.0f, benchmark_stopped_ ? " · stopped early" : "");

    if (!ImGui::BeginTable("benchmark", 9,
                           ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                               ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollY)) {
        ImGui::End();
        return;
    }

    ImGui::TableSetupColumn("Features");
    ImGui::TableSetupColumn("Classifier");
    ImGui::TableSetupColumn("Acc %", ImGuiTableColumnFlags_WidthFixed, 54.0f);
    ImGui::TableSetupColumn("+/-", ImGuiTableColumnFlags_WidthFixed, 48.0f);
    ImGui::TableSetupColumn("F1", ImGuiTableColumnFlags_WidthFixed, 54.0f);
    ImGui::TableSetupColumn("Fit ms", ImGuiTableColumnFlags_WidthFixed, 68.0f);
    ImGui::TableSetupColumn("Pred ms", ImGuiTableColumnFlags_WidthFixed, 68.0f);
    ImGui::TableSetupColumn("KB", ImGuiTableColumnFlags_WidthFixed, 64.0f);
    ImGui::TableSetupColumn("Rank", ImGuiTableColumnFlags_WidthFixed, 94.0f);
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableHeadersRow();

    for (const ic::BenchmarkRow& row : benchmark_) {
        ImGui::TableNextRow();

        ImGui::TableSetColumnIndex(0);
        IconText(IconForFeature(row.feature_kind), ic::FeatureKindName(row.feature_kind),
                 ImGui::GetColorU32(ImGuiCol_TextDisabled));
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(ic::ClassifierKindName(row.classifier_kind));

        if (!row.result.Ok()) {
            ImGui::TableSetColumnIndex(2);
            ImGui::TextDisabled("error");
            continue;
        }

        const float accuracy = row.result.evaluation.accuracy;

        ImGui::TableSetColumnIndex(2);
        // Percent, as everywhere else in the app, so the "best" above reads the same.
        if (accuracy >= best) {
            ImGui::TextColored(kGood, "%.1f", accuracy * 100.0f);
        } else {
            ImGui::Text("%.1f", accuracy * 100.0f);
        }
        ImGui::TableSetColumnIndex(3);
        ImGui::TextDisabled("%.1f", row.result.accuracy_stddev * 100.0f);
        ImGui::TableSetColumnIndex(4);
        ImGui::Text("%.3f", row.result.evaluation.MacroF1());
        ImGui::TableSetColumnIndex(5);
        ImGui::Text("%.1f", row.result.fit_milliseconds);
        ImGui::TableSetColumnIndex(6);
        ImGui::Text("%.1f", row.result.predict_milliseconds);
        ImGui::TableSetColumnIndex(7);
        ImGui::Text("%.1f", static_cast<double>(row.result.model_bytes) / 1024.0);

        ImGui::TableSetColumnIndex(8);
        ImGui::ProgressBar(accuracy, ImVec2(-1.0f, ImGui::GetTextLineHeight() * 0.6f), "");
    }

    ImGui::EndTable();
    ImGui::End();
}

std::vector<StatusItem> TrainingPanel::StatusItems(const DatasetPanel& dataset) const {
    std::vector<StatusItem> items;
    char buffer[128];

    const ic::Dataset& data = dataset.GetDataset();
    if (data.Empty()) {
        items.push_back({Icon::kFolder, "no dataset", 0});
    } else {
        std::snprintf(buffer, sizeof(buffer), "%s · %zu · %zu cls",
                      dataset.DatasetName().c_str(), data.samples.size(), data.ClassCount());
        items.push_back({Icon::kFolder, buffer, 0});
    }

    items.push_back({IconForFeature(spec_.feature_kind),
                     ic::FeatureKindName(spec_.feature_kind), 0});
    items.push_back({IconForClassifier(spec_.classifier_kind),
                     ic::ClassifierKindName(spec_.classifier_kind), 0});

    if (running_ && live_) {
        const int epoch = live_->epoch.load();
        const int total = live_->total_epochs.load();
        if (total > 0 && live_->fold_count > 1) {
            std::snprintf(buffer, sizeof(buffer), "fold %d / %d, epoch %d / %d",
                          live_->fold.load(), live_->fold_count, epoch, total);
        } else if (total > 0) {
            std::snprintf(buffer, sizeof(buffer), "epoch %d / %d", epoch, total);
        } else {
            std::snprintf(buffer, sizeof(buffer), "running %.0f%%",
                          live_->progress.load() * 100.0f);
        }
        items.push_back({Icon::kPlay, buffer, ImGui::GetColorU32(kCyan)});
    } else if (has_result_ && result_.Ok()) {
        std::snprintf(buffer, sizeof(buffer), "%.1f%%", result_.evaluation.accuracy * 100.0f);
        items.push_back({Icon::kTarget, buffer, ImGui::GetColorU32(kGood)});
    } else {
        items.push_back({Icon::kTarget, "no result", 0});
    }

    std::snprintf(buffer, sizeof(buffer), "%d / %d threads", spec_.thread_count,
                  ic::HardwareThreadCount());
    items.push_back({Icon::kCpu, buffer, 0});

    // Which processor actually ran the last result matters when reading a timing, so
    // it belongs on the status bar rather than only in a settings panel.
    const ic::GpuInfo& gpu = ic::GpuStatus();
    if (!gpu.available) {
        items.push_back({Icon::kZap, "CPU only", 0});
    } else if (ic::GpuEnabled()) {
        std::snprintf(buffer, sizeof(buffer), "GPU %d.%d", gpu.compute_major,
                      gpu.compute_minor);
        items.push_back({Icon::kZap, buffer, ImGui::GetColorU32(kGood)});
    } else {
        items.push_back({Icon::kZap, "GPU off", 0});
    }

    return items;
}

std::string TrainingPanel::StatusTrailing() const {
    char buffer[128];
    if (running_) {
        std::snprintf(buffer, sizeof(buffer), "working · seed %u", spec_.seed);
    } else if (has_result_ && result_.Ok()) {
        std::snprintf(buffer, sizeof(buffer), "run %d · %.0f ms · seed %u", run_counter_,
                      last_wall_ms_, spec_.seed);
    } else {
        std::snprintf(buffer, sizeof(buffer), "ready · seed %u", spec_.seed);
    }
    return buffer;
}

}  // namespace gui
