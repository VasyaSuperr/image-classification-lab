// Distances, k-NN, nearest centroid and feature scaling.
#include "ic/classifier.h"

#include "ic/gpu.h"
#include "ic/parallel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include "common_types.h"

namespace ic {
namespace {
float EuclideanDistance(const float* a, const float* b, Index count) {
    float sum = 0.0f;
    for (const Index i : Indices(count)) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

float ManhattanDistance(const float* a, const float* b, Index count) {
    float sum = 0.0f;
    for (const Index i : Indices(count)) {
        sum += std::abs(a[i] - b[i]);
    }
    return sum;
}

// косинусна відстань: одиниця мінус косинус кута
float CosineDistance(const float* a, const float* b, Index count) {
    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    for (const Index i : Indices(count)) {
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

// типовий варіант: кожен потік обробляє свій рядок
std::vector<Prediction> Classifier::PredictBatch(const FeatureMatrix& features,
                                                 const IndexVec& rows,
                                                 int thread_count,
                                                 const TrainingContext& context) const {
    std::vector<Prediction> predictions(rows.size());
    ParallelFor(
        rows.size(),
        [&](Index i) {
            if (context.Cancelled()) {
                return;
            }
            predictions[i] = Predict(features.Row(rows[i]), features.columns);
        },
        thread_count);
    return predictions;
}

float Distance(const float* a, const float* b, Index count, DistanceMetric metric) {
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

// навчання немає - лише запам'ятовуємо рядки
void KnnClassifier::Fit(const FeatureMatrix& features, const IndexVec& rows,
                        Index class_count, const TrainingContext& context) {
    columns_ = features.columns;
    class_count_ = class_count;
    data_.clear();
    labels_.clear();
    data_.resize(rows.size() * columns_);
    labels_.reserve(rows.size());

    for (const Index i : Indices(rows.size())) {
        std::copy_n(features.Row(rows[i]), columns_, data_.begin() + i * columns_);
        labels_.push_back(features.labels[rows[i]]);
    }

    context.Report(1.0f);
}

namespace {
// k найменших відстаней і підрахунок голосів
Prediction VoteOnDistances(const float* distances, const std::vector<int>& labels,
                           Index class_count, const KnnParams& params) {
    Prediction prediction;
    prediction.scores.assign(class_count, 0.0f);

    const Index k =
        std::min(AsIndex(std::max(1, params.k)), labels.size());

    std::vector<std::pair<float, int>> neighbours;
    neighbours.reserve(labels.size());
    for (const Index i : Indices(labels.size())) {
        neighbours.emplace_back(distances[i], labels[i]);
    }

    std::partial_sort(neighbours.begin(), neighbours.begin() + static_cast<long long>(k),
                      neighbours.end(),
                      [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

    for (const Index i : Indices(k)) {
        const auto& [distance, label] = neighbours[i];
        if (label < 0 || AsIndex(label) >= class_count) {
            continue;
        }
        const float weight = params.distance_weighted ? 1.0f / (distance + 1e-6f) : 1.0f;
        prediction.scores[AsIndex(label)] += weight;
    }

    prediction.label = static_cast<int>(std::distance(
        prediction.scores.begin(),
        std::max_element(prediction.scores.begin(), prediction.scores.end())));
    return prediction;
}

}

// відстані до всіх збережених рядків, далі голосування
Prediction KnnClassifier::Predict(const float* features, Index count) const {
    if (labels_.empty() || count != columns_) {
        Prediction prediction;
        prediction.scores.assign(class_count_, 0.0f);
        return prediction;
    }

    FloatVec distances(labels_.size());
    for (const Index i : Indices(labels_.size())) {
        distances[i] =
            Distance(features, data_.data() + i * columns_, columns_, params_.metric);
    }

    return VoteOnDistances(distances.data(), labels_, class_count_, params_);
}

// за наявності відеокарти всі відстані рахуються на ній
std::vector<Prediction> KnnClassifier::PredictBatch(const FeatureMatrix& features,
                                                    const IndexVec& rows,
                                                    int thread_count,
                                                    const TrainingContext& context) const {
    if (!GpuEnabled() || labels_.empty() || rows.empty() || features.columns != columns_) {
        return Classifier::PredictBatch(features, rows, thread_count, context);
    }

    std::vector<Prediction> predictions(rows.size());

    const Index block = std::max<Index>(
        1, (64u * 1024u * 1024u) / (labels_.size() * sizeof(float)));

    FloatVec queries;
    FloatVec distances;

    for (Index start = 0; start < rows.size(); start += block) {
        if (context.Cancelled()) {
            break;
        }
        const Index count = std::min(block, rows.size() - start);

        queries.resize(count * columns_);
        for (const Index i : Indices(count)) {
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
            [&](Index i) {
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

// центроїд класу - середнє його рядків
void NearestCentroidClassifier::Fit(const FeatureMatrix& features,
                                    const IndexVec& rows,
                                    Index class_count,
                                    const TrainingContext& context) {
    columns_ = features.columns;
    class_count_ = class_count;
    centroids_.assign(class_count * columns_, 0.0f);

    IndexVec counts(class_count, 0);
    for (Index row : rows) {
        const int label = features.labels[row];
        if (label < 0 || AsIndex(label) >= class_count) {
            continue;
        }

        const float* source = features.Row(row);
        float* target = centroids_.data() + AsIndex(label) * columns_;
        for (const Index c : Indices(columns_)) {
            target[c] += source[c];
        }
        ++counts[AsIndex(label)];
    }

    for (const Index label : Indices(class_count)) {
        if (counts[label] == 0) {
            continue;
        }
        float* target = centroids_.data() + label * columns_;
        for (const Index c : Indices(columns_)) {
            target[c] /= AsFloat(counts[label]);
        }
    }

    context.Report(1.0f);
}

// перемагає клас із найближчим центроїдом
Prediction NearestCentroidClassifier::Predict(const float* features,
                                              Index count) const {
    Prediction prediction;
    prediction.scores.assign(class_count_, 0.0f);
    if (centroids_.empty() || count != columns_) {
        return prediction;
    }

    float best = std::numeric_limits<float>::max();
    for (const Index label : Indices(class_count_)) {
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
                              const IndexVec& rows, Standardisation& out) {
    const Index columns = features.columns;
    std::vector<double> sum(columns, 0.0);
    std::vector<double> squares(columns, 0.0);
    for (Index row : rows) {
        const float* values = features.Row(row);
        for (const Index c : Indices(columns)) {
            sum[c] += values[c];
            squares[c] += static_cast<double>(values[c]) * values[c];
        }
    }

    const double count = static_cast<double>(std::max<Index>(rows.size(), 1));
    out.mean.assign(columns, 0.0f);
    out.scale.assign(columns, 1.0f);
    for (const Index c : Indices(columns)) {
        const double mean = sum[c] / count;
        const double variance = std::max(0.0, squares[c] / count - mean * mean);
        out.mean[c] = AsFloat(mean);
        out.scale[c] = variance > 1e-12 ? AsFloat(1.0 / std::sqrt(variance)) : 1.0f;
    }

    FeatureMatrix scaled;
    scaled.rows = rows.size();
    scaled.columns = columns;
    scaled.data.resize(scaled.rows * columns);
    scaled.labels.resize(scaled.rows);
    for (const Index i : Indices(rows.size())) {
        const float* values = features.Row(rows[i]);
        float* target = scaled.data.data() + i * columns;
        for (const Index c : Indices(columns)) {
            target[c] = (values[c] - out.mean[c]) * out.scale[c];
        }
        scaled.labels[i] = features.labels[rows[i]];
    }
    return scaled;
}

// перерахунок ваг: w = w' * scale, b = b' - sum(w' * scale * mean)
void FoldStandardisation(const Standardisation& standardisation, FloatVec& weights,
                         FloatVec& bias, Index classes, Index columns) {
    for (const Index k : Indices(classes)) {
        float* row = weights.data() + k * columns;
        double shift = 0.0;
        for (const Index c : Indices(columns)) {
            row[c] *= standardisation.scale[c];
            shift += static_cast<double>(row[c]) * standardisation.mean[c];
        }
        bias[k] -= AsFloat(shift);
    }
}

}
