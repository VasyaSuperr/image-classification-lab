#pragma once

#include "training_panel.h"

#include "ic/advisor.h"

#include <string>
#include <vector>

namespace gui {

// Turns a benchmark table into a recommendation: the user says what matters (accuracy,
// prediction speed, training speed, model size), the panel ranks every measured
// combination, marks the Pareto front and says in measured terms why each one ranks
// where it does. It works on the benchmark just run, or on a saved benchmark CSV.
class AdvisorPanel {
public:
    explicit AdvisorPanel(TrainingPanel& training_panel);

    void Draw();

    // A plain-text account of the current advice, for the assistant to explain.
    // Empty when there is nothing to advise on.
    std::string Summary() const;

    // The table the advice is drawn from, session or CSV, for checking a claim about
    // where an algorithm stands.
    const std::vector<ic::AdvisorEntry>& MeasuredEntries() const { return Entries(); }

    // The file the table was loaded from, empty when it is the benchmark run in this
    // session.
    std::string CsvName() const { return source_ == Source::kCsv ? csv_name_ : std::string{}; }

private:
    enum class Source { kSession, kCsv };

    const std::vector<ic::AdvisorEntry>& Entries() const;
    void LoadCsv();
    void DrawWeights();
    void DrawTable(const std::vector<ic::Recommendation>& ranked);
    void DrawScatter(const std::vector<ic::Recommendation>& ranked);
    void DrawReasons(const std::vector<ic::Recommendation>& ranked);

    TrainingPanel& training_;

    ic::AdvisorWeights weights_;
    Source source_ = Source::kSession;
    std::vector<ic::AdvisorEntry> session_entries_;
    std::vector<ic::AdvisorEntry> csv_entries_;
    std::string csv_name_;
    std::string error_;
    int selected_ = -1;  // entry index, -1 follows the top recommendation
};

}  // namespace gui
