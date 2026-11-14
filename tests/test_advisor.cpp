#include "ic/advisor.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

namespace {

ic::AdvisorEntry Entry(ic::ClassifierKind kind, float accuracy, double predict, double fit,
                       double kb, float stddev = 0.0f) {
    ic::AdvisorEntry e;
    e.classifier_kind = kind;
    e.accuracy = accuracy;
    e.predict_ms_per_image = predict;
    e.fit_ms = fit;
    e.model_kb = kb;
    e.accuracy_stddev = stddev;
    return e;
}

// Accurate but slow, fast but rough, and one that is worse than the first on
// everything, which is the case the Pareto front exists to rule out.
std::vector<ic::AdvisorEntry> Table() {
    return {
        Entry(ic::ClassifierKind::kCnn, 0.90f, 5.0, 60000.0, 40.0),
        Entry(ic::ClassifierKind::kNearestCentroid, 0.70f, 0.01, 5.0, 2.0),
        Entry(ic::ClassifierKind::kKnn, 0.85f, 50.0, 70000.0, 9000.0),
    };
}

bool Mentions(const ic::Recommendation& r, const std::string& fragment) {
    for (const std::string& reason : r.reasons) {
        if (reason.find(fragment) != std::string::npos) {
            return true;
        }
    }
    return false;
}

}  // namespace

TEST_CASE("Accuracy alone ranks the most accurate first") {
    const std::vector<ic::Recommendation> ranked = ic::Recommend(Table(), {});
    REQUIRE(ranked.size() == 3);
    CHECK(ranked[0].entry == 0);
    CHECK(ranked[0].score == Catch::Approx(1.0f));
    CHECK(Mentions(ranked[0], "most accurate"));
}

TEST_CASE("Weighting prediction speed moves the fast model to the top") {
    ic::AdvisorWeights weights;
    weights.accuracy = 0.2f;
    weights.predict_speed = 1.0f;
    const std::vector<ic::Recommendation> ranked = ic::Recommend(Table(), weights);
    CHECK(ranked[0].entry == 1);
    CHECK(Mentions(ranked[0], "fastest to classify"));
}

TEST_CASE("A model worse on every weighted property is off the Pareto front") {
    ic::AdvisorWeights weights;
    weights.predict_speed = 1.0f;
    weights.small_model = 1.0f;
    const std::vector<bool> front = ic::ParetoFront(Table(), weights);
    CHECK(front[0]);
    CHECK(front[1]);
    CHECK_FALSE(front[2]);

    for (const ic::Recommendation& r : ic::Recommend(Table(), weights)) {
        if (r.entry == 2) {
            CHECK_FALSE(r.pareto);
            CHECK(Mentions(r, "at least as good on everything"));
        }
    }
}

TEST_CASE("With accuracy alone, only the most accurate is on the front") {
    const std::vector<bool> front = ic::ParetoFront(Table(), {});
    CHECK(front == std::vector<bool>{true, false, false});
}

TEST_CASE("A lead smaller than the fold spread is called out as possible noise") {
    const std::vector<ic::AdvisorEntry> close = {
        Entry(ic::ClassifierKind::kMlp, 0.905f, 1.0, 100.0, 50.0, 0.01f),
        Entry(ic::ClassifierKind::kSvm, 0.900f, 1.0, 100.0, 50.0, 0.01f),
    };
    const std::vector<ic::Recommendation> ranked = ic::Recommend(close, {});
    CHECK(Mentions(ranked[1], "may be noise"));
}

TEST_CASE("Advice can be read back from a benchmark CSV") {
    ic::BenchmarkRow row;
    row.feature_kind = ic::FeatureKind::kHog;
    row.classifier_kind = ic::ClassifierKind::kMlp;
    row.result.evaluation.accuracy = 0.595f;
    row.result.accuracy_stddev = 0.0f;
    row.result.fit_milliseconds = 156000.0;
    row.result.predict_milliseconds = 19.0;
    row.result.model_bytes = 84 * 1024;
    row.result.test_count = 10000;

    ic::BenchmarkRow failed;
    failed.result.error = "cancelled";

    std::vector<ic::AdvisorEntry> entries;
    REQUIRE(ic::AdvisorEntriesFromCsv(ic::BenchmarkToCsv({row, failed}), entries));
    REQUIRE(entries.size() == 1);
    CHECK(entries[0].feature_kind == ic::FeatureKind::kHog);
    CHECK(entries[0].classifier_kind == ic::ClassifierKind::kMlp);
    CHECK(entries[0].accuracy == Catch::Approx(0.595f));
    CHECK(entries[0].predict_ms_per_image == Catch::Approx(0.0019));
    CHECK(entries[0].model_kb == Catch::Approx(84.0));

    const std::vector<ic::AdvisorEntry> direct = ic::AdvisorEntriesFromBenchmark({row, failed});
    REQUIRE(direct.size() == 1);
    CHECK(direct[0].predict_ms_per_image == Catch::Approx(entries[0].predict_ms_per_image));
}

TEST_CASE("Text that is not a benchmark CSV yields nothing") {
    std::vector<ic::AdvisorEntry> entries;
    CHECK_FALSE(ic::AdvisorEntriesFromCsv("hello\nworld\n", entries));
    CHECK(entries.empty());
}
