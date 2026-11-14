// Ranks measured models by what the user cares about.
#pragma once

#include "ic/experiment.h"

#include <cstddef>
#include <string>
#include <vector>

namespace ic {
// one measured combination: features + classifier
struct AdvisorEntry {
    FeatureKind feature_kind = FeatureKind::kRawPixels;
    ClassifierKind classifier_kind = ClassifierKind::kKnn;
    float accuracy = 0.0f;
    float accuracy_stddev = 0.0f;
    double fit_ms = 0.0;
    double predict_ms_per_image = 0.0;
    double model_kb = 0.0;
};

std::vector<AdvisorEntry> AdvisorEntriesFromBenchmark(const std::vector<BenchmarkRow>& rows);

bool AdvisorEntriesFromCsv(const std::string& text, std::vector<AdvisorEntry>& entries);

// how much each property matters, 0..1
struct AdvisorWeights {
    float accuracy = 1.0f;
    float predict_speed = 0.0f;
    float train_speed = 0.0f;
    float small_model = 0.0f;
};

// a place in the ranking with the reasons for it
struct Recommendation {
    std::size_t entry = 0;
    float score = 0.0f;
    bool pareto = false;
    std::vector<std::string> reasons;
};

// best first
std::vector<Recommendation> Recommend(const std::vector<AdvisorEntry>& entries,
                                      const AdvisorWeights& weights);

// true for entries nothing else beats on every property
std::vector<bool> ParetoFront(const std::vector<AdvisorEntry>& entries,
                              const AdvisorWeights& weights);

}
