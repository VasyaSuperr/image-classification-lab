// Distances, k-NN, nearest centroid and feature scaling.
#include "ic/classifier.h"

#include "ic/gpu.h"
#include "ic/parallel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace ic {
namespace {
float EuclideanDistance(const float* a, const float* b, std::size_t count) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

float ManhattanDistance(const float* a, const float* b, std::size_t count) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        sum += std::abs(a[i] - b[i]);
    }
    return sum;
}

// 1 - cosine of the angle between the vectors
float CosineDistance(const float* a, const float* b, std::size_t count) {
    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    const float denominator = std::sqrt(norm_a) * std::sqrt(norm_b);
    if (denominator <= 0.0f) {
        return 1.0f;
    }
    return 1.0f - dot / denominator;
}

}

const char* DistanceMetricName(DistanceMetric metric) {
    switch (metric) {
        case DistanceMetric::kEuclidean:
            return "Euclidean";
        case DistanceMetric::kManhattan:
            return "Manhattan";
        case DistanceMetric::kCosine:
            return "Cosine";
    }
    return "Unknown";
}

// default: one row per thread at a time
std::vector<Prediction> Classifier::PredictBatch(const FeatureMatrix& features,
                                                 const std::vector<std::size_t>& rows,
                                                 int thread_count,
                                                 const TrainingContext& context) const {
    std::vector<Prediction> predictions(rows.size());
    ParallelFor(
        rows.size(),
        [&](std::size_t i) {
            if (context.Cancelled()) {
                return;
            }
            predictions[i] = Predict(features.Row(rows[i]), features.columns);
        },
        thread_count);
    return predictions;
}

float Distance(const float* a, const float* b, std::size_t count, DistanceMetric metric) {
    switch (metric) {
        case DistanceMetric::kManhattan:
            return ManhattanDistance(a, b, count);
        case DistanceMetric::kCosine:
            return CosineDistance(a, b, count);
        case DistanceMetric::kEuclidean:
            break;
    }
    return EuclideanDistance(a, b, count);
}

KnnClassifier::KnnClassifier(const KnnParams& params) : params_(params) {}

// nothing to learn, just copy the rows
void KnnClassifier::Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                        std::size_t class_count, const TrainingContext& context) {
    columns_ = features.columns;
    class_count_ = class_count;
    data_.clear();
    labels_.clear();
    data_.resize(rows.size() * columns_);
    labels_.reserve(rows.size());

    for (std::size_t i = 0; i < rows.size(); ++i) {
        std::copy_n(features.Row(rows[i]), columns_, data_.begin() + i * columns_);
        labels_.push_back(features.labels[rows[i]]);
    }

    context.Report(1.0f);
}

namespace {
// take the k smallest distances and count the votes
Prediction VoteOnDistances(const float* distances, const std::vector<int>& labels,
                           std::size_t class_count, const KnnParams& params) {
    Prediction prediction;
    prediction.scores.assign(class_count, 0.0f);

    const std::size_t k =
        std::min(static_cast<std::size_t>(std::max(1, params.k)), labels.size());

    std::vector<std::pair<float, int>> neighbours;
    neighbours.reserve(labels.size());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        neighbours.emplace_back(distances[i], labels[i]);
    }

    std::partial_sort(neighbours.begin(), neighbours.begin() + static_cast<long long>(k),
                      neighbours.end(),
                      [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

    for (std::size_t i = 0; i < k; ++i) {
        const auto& [distance, label] = neighbours[i];
        if (label < 0 || static_cast<std::size_t>(label) >= class_count) {
            continue;
        }
        const float weight = params.distance_weighted ? 1.0f / (distance + 1e-6f) : 1.0f;
        prediction.scores[static_cast<std::size_t>(label)] += weight;
    }

    prediction.label = static_cast<int>(std::distance(
        prediction.scores.begin(),
        std::max_element(prediction.scores.begin(), prediction.scores.end())));
    return prediction;
}

}

// distance to every stored row, then vote
Prediction KnnClassifier::Predict(const float* features, std::size_t count) const {
    if (labels_.empty() || count != columns_) {
        Prediction prediction;
        prediction.scores.assign(class_count_, 0.0f);
        return prediction;
    }

    std::vector<float> distances(labels_.size());
    for (std::size_t i = 0; i < labels_.size(); ++i) {
        distances[i] =
            Distance(features, data_.data() + i * columns_, columns_, params_.metric);
    }

    return VoteOnDistances(distances.data(), labels_, class_count_, params_);
}

// all distances on the GPU when it is there
std::vector<Prediction> KnnClassifier::PredictBatch(const FeatureMatrix& features,
                                                    const std::vector<std::size_t>& rows,
                                                    int thread_count,
                                                    const TrainingContext& context) const {
    if (!GpuEnabled() || labels_.empty() || rows.empty() || features.columns != columns_) {
        return Classifier::PredictBatch(features, rows, thread_count, context);
    }

    std::vector<Prediction> predictions(rows.size());

    const std::size_t block = std::max<std::size_t>(
        1, (64u * 1024u * 1024u) / (labels_.size() * sizeof(float)));

    std::vector<float> queries;
    std::vector<float> distances;

    for (std::size_t start = 0; start < rows.size(); start += block) {
        if (context.Cancelled()) {
            break;
        }
        const std::size_t count = std::min(block, rows.size() - start);

        queries.resize(count * columns_);
        for (std::size_t i = 0; i < count; ++i) {
            std::copy_n(features.Row(rows[start + i]), columns_,
                        queries.begin() + i * columns_);
        }

        distances.resize(count * labels_.size());
        if (!GpuDistanceMatrix(queries.data(), count, data_.data(), labels_.size(), columns_,
                               params_.metric, distances.data())) {
            return Classifier::PredictBatch(features, rows, thread_count, context);
        }

        ParallelFor(
            count,
            [&](std::size_t i) {
                predictions[start + i] = VoteOnDistances(
                    distances.data() + i * labels_.size(), labels_, class_count_, params_);
            },
            thread_count);
    }

    return predictions;
}

std::size_t KnnClassifier::ModelSizeBytes() const {
    return data_.size() * sizeof(float) + labels_.size() * sizeof(int);
}

NearestCentroidClassifier::NearestCentroidClassifier(const CentroidParams& params)
    : params_(params) {}

// average the rows of each class
void NearestCentroidClassifier::Fit(const FeatureMatrix& features,
                                    const std::vector<std::size_t>& rows,
                                    std::size_t class_count,
                                    const TrainingContext& context) {
    columns_ = features.columns;
    class_count_ = class_count;
    centroids_.assign(class_count * columns_, 0.0f);

    std::vector<std::size_t> counts(class_count, 0);
    for (std::size_t row : rows) {
        const int label = features.labels[row];
        if (label < 0 || static_cast<std::size_t>(label) >= class_count) {
            continue;
        }

        const float* source = features.Row(row);
        float* target = centroids_.data() + static_cast<std::size_t>(label) * columns_;
        for (std::size_t c = 0; c < columns_; ++c) {
            target[c] += source[c];
        }
        ++counts[static_cast<std::size_t>(label)];
    }

    for (std::size_t label = 0; label < class_count; ++label) {
        if (counts[label] == 0) {
            continue;
        }
        float* target = centroids_.data() + label * columns_;
        for (std::size_t c = 0; c < columns_; ++c) {
            target[c] /= static_cast<float>(counts[label]);
        }
    }

    context.Report(1.0f);
}

// the nearest class mean wins
Prediction NearestCentroidClassifier::Predict(const float* features,
                                              std::size_t count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (centroids_.empty() || count != columns_) {
        return prediction;
    }

    float best = std::numeric_limits<float>::max();
    for (std::size_t label = 0; label < class_count_; ++label) {
        const float distance = Distance(features, centroids_.data() + label * columns_,
                                        columns_, params_.metric);
        prediction.scores[label] = -distance;
        if (distance < best) {
            best = distance;
            prediction.label = static_cast<int>(label);
        }
    }

    return prediction;
}

std::size_t NearestCentroidClassifier::ModelSizeBytes() const {
    return centroids_.size() * sizeof(float);
}

FeatureMatrix StandardiseRows(const FeatureMatrix& features,
                              const std::vector<std::size_t>& rows, Standardisation& out) {
    const std::size_t columns = features.columns;
    std::vector<double> sum(columns, 0.0);
    std::vector<double> squares(columns, 0.0);
    for (std::size_t row : rows) {
        const float* values = features.Row(row);
        for (std::size_t c = 0; c < columns; ++c) {
            sum[c] += values[c];
            squares[c] += static_cast<double>(values[c]) * values[c];
        }
    }

    const double count = static_cast<double>(std::max<std::size_t>(rows.size(), 1));
    out.mean.assign(columns, 0.0f);
    out.scale.assign(columns, 1.0f);
    for (std::size_t c = 0; c < columns; ++c) {
        const double mean = sum[c] / count;
        const double variance = std::max(0.0, squares[c] / count - mean * mean);
        out.mean[c] = static_cast<float>(mean);
        out.scale[c] = variance > 1e-12 ? static_cast<float>(1.0 / std::sqrt(variance)) : 1.0f;
    }

    FeatureMatrix scaled;
    scaled.rows = rows.size();
    scaled.columns = columns;
    scaled.data.resize(scaled.rows * columns);
    scaled.labels.resize(scaled.rows);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const float* values = features.Row(rows[i]);
        float* target = scaled.data.data() + i * columns;
        for (std::size_t c = 0; c < columns; ++c) {
            target[c] = (values[c] - out.mean[c]) * out.scale[c];
        }
        scaled.labels[i] = features.labels[rows[i]];
    }
    return scaled;
}

// w = w' * scale, b = b' - sum(w' * scale * mean)
void FoldStandardisation(const Standardisation& standardisation, std::vector<float>& weights,
                         std::vector<float>& bias, std::size_t classes, std::size_t columns) {
    for (std::size_t k = 0; k < classes; ++k) {
        float* row = weights.data() + k * columns;
        double shift = 0.0;
        for (std::size_t c = 0; c < columns; ++c) {
            row[c] *= standardisation.scale[c];
            shift += static_cast<double>(row[c]) * standardisation.mean[c];
        }
        bias[k] -= static_cast<float>(shift);
    }
}

}
