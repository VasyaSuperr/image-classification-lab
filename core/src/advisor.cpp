// Ranking of measured combinations.
#include "ic/advisor.h"

#include "ic/model_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace ic {
namespace {
constexpr double kFloor = 1e-3;

struct Criterion {
    float weight = 0.0f;
    double (*value)(const AdvisorEntry&) = nullptr;
    bool log_scale = false;
};

double Accuracy(const AdvisorEntry& e) { return e.accuracy; }
// times and sizes go on a log scale: they differ by orders of magnitude
double PredictSpeed(const AdvisorEntry& e) {
    return -std::log(std::max(e.predict_ms_per_image, kFloor));
}
double TrainSpeed(const AdvisorEntry& e) { return -std::log(std::max(e.fit_ms, kFloor)); }
double SmallModel(const AdvisorEntry& e) { return -std::log(std::max(e.model_kb, kFloor)); }

std::vector<Criterion> Criteria(const AdvisorWeights& weights) {
    const bool none = weights.accuracy <= 0.0f && weights.predict_speed <= 0.0f &&
                      weights.train_speed <= 0.0f && weights.small_model <= 0.0f;
    return {
        {none ? 1.0f : std::max(0.0f, weights.accuracy), &Accuracy, false},
        {std::max(0.0f, weights.predict_speed), &PredictSpeed, true},
        {std::max(0.0f, weights.train_speed), &TrainSpeed, true},
        {std::max(0.0f, weights.small_model), &SmallModel, true},
    };
}

std::string Name(const AdvisorEntry& e) {
    return std::string(FeatureKindName(e.feature_kind)) + " + " +
           ClassifierKindName(e.classifier_kind);
}

std::string Format(const char* pattern, double a, double b = 0.0) {
    char buffer[160];
    std::snprintf(buffer, sizeof(buffer), pattern, a, b);
    return buffer;
}

std::string Ratio(double ours, double theirs, const char* better, const char* worse) {
    ours = std::max(ours, kFloor);
    theirs = std::max(theirs, kFloor);
    if (ours * 2.0 <= theirs) {
        return Format("%.0fx ", theirs / ours) + better;
    }
    if (theirs * 2.0 <= ours) {
        return Format("%.0fx ", ours / theirs) + worse;
    }
    return {};
}

std::vector<std::string> SplitCsvLine(const std::string& line) {
    std::vector<std::string> cells;
    std::string cell;
    std::istringstream in(line);
    while (std::getline(in, cell, ',')) {
        cells.push_back(cell);
    }
    return cells;
}

}

std::vector<AdvisorEntry> AdvisorEntriesFromBenchmark(const std::vector<BenchmarkRow>& rows) {
    std::vector<AdvisorEntry> entries;
    for (const BenchmarkRow& row : rows) {
        if (!row.result.Ok()) {
            continue;
        }
        AdvisorEntry entry;
        entry.feature_kind = row.feature_kind;
        entry.classifier_kind = row.classifier_kind;
        entry.accuracy = row.result.evaluation.accuracy;
        entry.accuracy_stddev = row.result.CrossValidated() ? row.result.accuracy_stddev : 0.0f;
        entry.fit_ms = row.result.fit_milliseconds;
        entry.predict_ms_per_image =
            row.result.predict_milliseconds /
            static_cast<double>(std::max<std::size_t>(row.result.test_count, 1));
        entry.model_kb = static_cast<double>(row.result.model_bytes) / 1024.0;
        entries.push_back(entry);
    }
    return entries;
}

bool AdvisorEntriesFromCsv(const std::string& text, std::vector<AdvisorEntry>& entries) {
    entries.clear();
    std::istringstream in(text);
    std::string line;
    bool header = true;

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (header) {
            header = false;
            continue;
        }

        const std::vector<std::string> cells = SplitCsvLine(line);
        if (cells.size() < 11 || cells[2] == "error") {
            continue;
        }

        bool known_features = false;
        bool known_classifier = false;
        AdvisorEntry entry;
        entry.feature_kind = FeatureKindFromName(cells[0], &known_features);
        entry.classifier_kind = ClassifierKindFromName(cells[1], &known_classifier);
        if (!known_features || !known_classifier) {
            continue;
        }

        try {
            entry.accuracy = std::stof(cells[2]);
            entry.accuracy_stddev = std::stof(cells[5]);
            entry.fit_ms = std::stod(cells[6]);
            const double test = std::max(1.0, std::stod(cells[10]));
            entry.predict_ms_per_image = std::stod(cells[7]) / test;
            entry.model_kb = std::stod(cells[8]);
        } catch (const std::exception&) {
            continue;
        }
        entries.push_back(entry);
    }

    return !entries.empty();
}

// an entry stays if no other is at least as good everywhere
std::vector<bool> ParetoFront(const std::vector<AdvisorEntry>& entries,
                              const AdvisorWeights& weights) {
    std::vector<Criterion> criteria = Criteria(weights);
    criteria.erase(std::remove_if(criteria.begin(), criteria.end(),
                                  [](const Criterion& c) { return c.weight <= 0.0f; }),
                   criteria.end());

    std::vector<bool> front(entries.size(), true);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        for (std::size_t j = 0; j < entries.size() && front[i]; ++j) {
            if (i == j) {
                continue;
            }
            bool no_worse = true;
            bool better = false;
            for (const Criterion& c : criteria) {
                const double mine = c.value(entries[i]);
                const double theirs = c.value(entries[j]);
                if (theirs < mine) {
                    no_worse = false;
                    break;
                }
                if (theirs > mine) {
                    better = true;
                }
            }
            if (no_worse && better) {
                front[i] = false;
            }
        }
    }
    return front;
}

// normalise every property to 0..1, then a weighted sum
std::vector<Recommendation> Recommend(const std::vector<AdvisorEntry>& entries,
                                      const AdvisorWeights& weights) {
    std::vector<Recommendation> ranked;
    if (entries.empty()) {
        return ranked;
    }

    const std::vector<Criterion> criteria = Criteria(weights);
    float total_weight = 0.0f;
    for (const Criterion& c : criteria) {
        total_weight += c.weight;
    }

    std::vector<double> low(criteria.size());
    std::vector<double> high(criteria.size());
    for (std::size_t k = 0; k < criteria.size(); ++k) {
        low[k] = high[k] = criteria[k].value(entries[0]);
        for (const AdvisorEntry& e : entries) {
            low[k] = std::min(low[k], criteria[k].value(e));
            high[k] = std::max(high[k], criteria[k].value(e));
        }
    }

    const std::vector<bool> front = ParetoFront(entries, weights);

    for (std::size_t i = 0; i < entries.size(); ++i) {
        double score = 0.0;
        for (std::size_t k = 0; k < criteria.size(); ++k) {
            if (criteria[k].weight <= 0.0f) {
                continue;
            }
            const double span = high[k] - low[k];
            const double unit = span > 0.0 ? (criteria[k].value(entries[i]) - low[k]) / span : 1.0;
            score += criteria[k].weight * unit;
        }
        Recommendation r;
        r.entry = i;
        r.score = static_cast<float>(score / total_weight);
        r.pareto = front[i];
        ranked.push_back(r);
    }

    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const Recommendation& a, const Recommendation& b) {
                         return a.score > b.score;
                     });

    const auto best_of = [&](auto key) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < entries.size(); ++i) {
            if (key(entries[i]) > key(entries[best])) {
                best = i;
            }
        }
        return best;
    };
    const std::size_t most_accurate = best_of(&Accuracy);
    const std::size_t fastest_predict = best_of(&PredictSpeed);
    const std::size_t fastest_train = best_of(&TrainSpeed);
    const std::size_t smallest = best_of(&SmallModel);
    const AdvisorEntry& top = entries[ranked.front().entry];
    const AdvisorEntry& accurate = entries[most_accurate];

    for (std::size_t rank = 0; rank < ranked.size(); ++rank) {
        Recommendation& r = ranked[rank];
        const AdvisorEntry& e = entries[r.entry];

        if (r.entry == most_accurate) {
            r.reasons.push_back("the most accurate on the table");
        }
        if (r.entry == fastest_predict) {
            r.reasons.push_back("the fastest to classify an image");
        }
        if (r.entry == fastest_train) {
            r.reasons.push_back("the fastest to train");
        }
        if (r.entry == smallest) {
            r.reasons.push_back("the smallest model");
        }

        if (r.entry != most_accurate) {
            std::string line = Format("%.1f points below the most accurate",
                                      (accurate.accuracy - e.accuracy) * 100.0);
            std::vector<std::string> gains;
            for (const std::string& part :
                 {Ratio(e.predict_ms_per_image, accurate.predict_ms_per_image,
                        "faster to classify", "slower to classify"),
                  Ratio(e.fit_ms, accurate.fit_ms, "faster to train", "slower to train"),
                  Ratio(e.model_kb, accurate.model_kb, "smaller", "larger")}) {
                if (!part.empty()) {
                    gains.push_back(part);
                }
            }
            for (std::size_t g = 0; g < gains.size(); ++g) {
                line += (g == 0 ? ", " : " and ") + gains[g];
            }
            r.reasons.push_back(line);
        }

        if (rank > 0) {
            const float spread = std::max(top.accuracy_stddev, e.accuracy_stddev);
            if (spread > 0.0f && std::fabs(top.accuracy - e.accuracy) <= spread) {
                r.reasons.push_back("accuracy within the fold-to-fold spread of " + Name(top) +
                                    ", so the gap may be noise");
            }
        }

        if (r.pareto) {
            r.reasons.push_back("nothing on the table beats it on every property you weighted");
        } else {
            for (std::size_t j = 0; j < entries.size(); ++j) {
                if (front[j] && j != r.entry) {
                    bool dominates = true;
                    for (const Criterion& c : criteria) {
                        if (c.weight > 0.0f && c.value(entries[j]) < c.value(e)) {
                            dominates = false;
                            break;
                        }
                    }
                    if (dominates) {
                        r.reasons.push_back(Name(entries[j]) +
                                            " is at least as good on everything you weighted");
                        break;
                    }
                }
            }
        }
    }

    return ranked;
}

}
