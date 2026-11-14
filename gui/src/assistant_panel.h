#pragma once

#include "advisor_panel.h"
#include "assistant.h"
#include "dataset_panel.h"
#include "training_panel.h"
#include "tuner_panel.h"
#include "verify_panel.h"

#include "ic/answer_check.h"
#include "ic/reference.h"

#include <future>
#include <string>
#include <vector>

namespace gui {

// A chat about the results on screen. Every question is sent together with the
// measurements the program has (dataset, last run, advice, parameter search), and the
// model is told to answer from those alone: the numbers come from the program, the
// language model only puts them into words. What it is sent also includes the
// classifier, features and parameters selected on screen with their reference entry,
// and every answer can be checked afterwards against that same context.
class AssistantPanel {
public:
    AssistantPanel(const DatasetPanel& dataset_panel, const TrainingPanel& training_panel,
                   const AdvisorPanel& advisor_panel, const TunerPanel& tuner_panel,
                   VerifyPanel& verify_panel);

    void Draw();

private:
    // One message with what is needed to check it later: the context the model was
    // shown and the classifier selected when the question was asked.
    struct Turn {
        ChatMessage message;
        std::string context;
        ic::ClassifierKind classifier = ic::ClassifierKind::kKnn;
        bool checked = false;
        ic::AnswerCheck check;
    };

    // language: of the REFERENCE block; the Ukrainian one for a Ukrainian question.
    std::string BuildContext(ic::Language language) const;
    // The Advisor's table was loaded from a file of another dataset than the open one.
    bool TableFromAnotherDataset() const;
    void DrawQuestions();
    void DrawCheck(Turn& turn);
    void Send(const std::string& question);
    void Collect();
    void DrawSettings();
    void RefreshModels();
    void CollectModels();

    const DatasetPanel& dataset_;
    const TrainingPanel& training_;
    const AdvisorPanel& advisor_;
    const TunerPanel& tuner_;
    VerifyPanel& verify_;

    AssistantSettings settings_;
    std::vector<std::string> ollama_models_;
    std::string models_error_;
    bool models_listed_ = false;
    // The list is fetched off the interface thread: the first WinHTTP request of a run
    // can take many seconds, and asked from Draw it froze the window white at start-up.
    struct ModelList {
        std::vector<std::string> names;
        std::string error;
    };
    std::future<ModelList> models_pending_;
    char key_buffer_[256] = {};
    char compatible_url_[256] = {};
    char compatible_key_[256] = {};
    char compatible_model_[128] = {};
    char input_[2048] = {};

    std::vector<Turn> history_;
    std::string pending_context_;
    ic::ClassifierKind pending_classifier_ = ic::ClassifierKind::kKnn;
    std::future<AssistantReply> pending_;
    bool waiting_ = false;
    std::string error_;
    bool scroll_to_bottom_ = false;
};

}  // namespace gui
