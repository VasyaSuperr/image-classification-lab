// Random search for good parameters within a time budget.
#pragma once

#include "ic/experiment.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ic {
struct TuneSpec {
    ExperimentSpec base;
    double budget_seconds = 300.0;
    int max_trials = 0;
    float validation_fraction = 0.2f;
    std::uint32_t seed = 7;
};

struct TuneTrial {
    int index = 0;
    std::string description;
    float validation_accuracy = 0.0f;
    double seconds = 0.0;
    std::string error;
    ExperimentSpec spec;
};

struct TuneResult {
    std::vector<TuneTrial> trials;
    int best = -1;
    bool exhausted = false;
    std::size_t validation_count = 0;
    std::string error;

    bool Ok() const { return error.empty() && best >= 0; }
    float Gain() const;
};

// one random set of parameters
ExperimentSpec DrawParameters(const ExperimentSpec& base, std::uint32_t seed,
                              std::string* description);

std::string DescribeParameters(const ExperimentSpec& spec);

// scored on a validation part, never on the test
TuneResult Tune(const Dataset& dataset, const PreprocessSpec& preprocess, const TuneSpec& spec,
                const TrainingContext& context = {},
                const std::function<void(const TuneTrial&)>& on_trial = {});

}
