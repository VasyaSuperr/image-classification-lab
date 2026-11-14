// Trying a range of values for one parameter.
#pragma once

#include "ic/experiment.h"

#include <functional>
#include <string>
#include <vector>

namespace ic {
// a parameter and the values worth trying
struct SweepAxis {
    const char* id = "";
    const char* label = "";
    std::vector<float> values;
    std::vector<const char*> value_names;
    bool log_scale = false;
    float minimum = 0.0f;
    float maximum = 0.0f;
    std::vector<const char*> aliases;

    bool Categorical() const { return !value_names.empty(); }
};

std::vector<SweepAxis> SweepAxes(ClassifierKind kind);

bool SetParameter(ExperimentSpec& spec, const std::string& id, float value);
bool GetParameter(const ExperimentSpec& spec, const std::string& id, float* value);

std::string FormatValue(const SweepAxis& axis, float value);

struct SweepSpec {
    ExperimentSpec base;
    std::string parameter;
    std::vector<float> values;
    float validation_fraction = 0.2f;
};

struct SweepPoint {
    float value = 0.0f;
    float validation_accuracy = 0.0f;
    double seconds = 0.0;
    std::string error;
};

struct SweepResult {
    std::string parameter;
    std::vector<SweepPoint> points;
    int best = -1;
    std::size_t validation_count = 0;
    std::string error;

    bool Ok() const { return error.empty() && best >= 0; }
};

constexpr float kSweepMinNoisePoints = 0.5f;
// differences smaller than this are noise
float SweepNoisePoints(float accuracy, std::size_t validation_count);

// scored on a validation part, never on the test
SweepResult Sweep(const Dataset& dataset, const PreprocessSpec& preprocess,
                  const SweepSpec& spec, const TrainingContext& context = {},
                  const std::function<void(const SweepPoint&)>& on_point = {});

}
