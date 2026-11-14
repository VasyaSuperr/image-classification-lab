// Common interface of all classifiers, plus k-NN and nearest centroid.
#pragma once

#include "ic/features.h"

#include <atomic>
#include <iosfwd>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ic {
// sent to the interface after every epoch
struct EpochUpdate {
    int epoch = 0;
    int total_epochs = 0;
    float loss = 0.0f;
    float train_accuracy = 0.0f;
};

// lets the caller stop a long fit and watch its progress
struct TrainingContext {
    std::atomic<bool>* cancelled = nullptr;
    std::atomic<float>* progress = nullptr;
    std::function<void(const EpochUpdate&)> on_epoch;
    float progress_from = 0.0f;
    float progress_span = 1.0f;

    bool Cancelled() const { return cancelled != nullptr && cancelled->load(); }
    void Report(float value) const {
        if (progress != nullptr) {
            progress->store(progress_from + progress_span * value);
        }
    }
    void ReportEpoch(const EpochUpdate& update) const {
        if (on_epoch) {
            on_epoch(update);
        }
    }
};

// the answer and a score for every class
struct Prediction {
    int label = 0;
    std::vector<float> scores;
};

// every model implements this
class Classifier {
public:
    virtual ~Classifier() = default;

    virtual void Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
                     std::size_t class_count, const TrainingContext& context) = 0;

    virtual Prediction Predict(const float* features, std::size_t count) const = 0;

    // many rows at once, on threads or on the GPU
    virtual std::vector<Prediction> PredictBatch(const FeatureMatrix& features,
                                                 const std::vector<std::size_t>& rows,
                                                 int thread_count,
                                                 const TrainingContext& context) const;

    virtual std::string Name() const = 0;

    virtual bool SupportsInstantParameterChange() const { return false; }

    virtual std::size_t ModelSizeBytes() const { return 0; }

    virtual const std::vector<float>& LossHistory() const {
        static const std::vector<float> kEmpty;
        return kEmpty;
    }

    virtual void Serialise(std::ostream& out) const = 0;
    virtual bool Deserialise(std::istream& in) = 0;
};

// mean and scale of every feature, for the linear models
struct Standardisation {
    std::vector<float> mean;
    std::vector<float> scale;
};

// zero mean, unit variance, from the given rows only
FeatureMatrix StandardiseRows(const FeatureMatrix& features,
                              const std::vector<std::size_t>& rows, Standardisation& out);

// moves the scaling into the weights after training
void FoldStandardisation(const Standardisation& standardisation, std::vector<float>& weights,
                         std::vector<float>& bias, std::size_t classes, std::size_t columns);

// binary helpers for saving models
void WriteScalar(std::ostream& out, std::uint64_t value);
void WriteScalar(std::ostream& out, float value);
void WriteFloats(std::ostream& out, const std::vector<float>& values);
void WriteInts(std::ostream& out, const std::vector<int>& values);

bool ReadScalar(std::istream& in, std::uint64_t& value);
bool ReadScalar(std::istream& in, float& value);
bool ReadFloats(std::istream& in, std::vector<float>& values);
bool ReadInts(std::istream& in, std::vector<int>& values);

enum class DistanceMetric {
    kEuclidean,
    kManhattan,
    kCosine,
};

const char* DistanceMetricName(DistanceMetric metric);

struct KnnParams {
    int k = 3;
    DistanceMetric metric = DistanceMetric::kEuclidean;
    bool distance_weighted = false;
};

// k nearest neighbours: keeps the training rows, votes when asked
class KnnClassifier : public Classifier {
public:
    explicit KnnClassifier(const KnnParams& params = {});

    void SetParams(const KnnParams& params) { params_ = params; }
    const KnnParams& Params() const { return params_; }

    void Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
             std::size_t class_count, const TrainingContext& context) override;
    Prediction Predict(const float* features, std::size_t count) const override;
    std::vector<Prediction> PredictBatch(const FeatureMatrix& features,
                                         const std::vector<std::size_t>& rows,
                                         int thread_count,
                                         const TrainingContext& context) const override;
    std::string Name() const override { return "k-NN"; }
    bool SupportsInstantParameterChange() const override { return true; }
    std::size_t ModelSizeBytes() const override;
    void Serialise(std::ostream& out) const override;
    bool Deserialise(std::istream& in) override;

    const std::vector<float>& StoredRows() const { return data_; }
    const std::vector<int>& StoredLabels() const { return labels_; }
    std::size_t Columns() const { return columns_; }

private:
    KnnParams params_;
    std::vector<float> data_;
    std::vector<int> labels_;
    std::size_t columns_ = 0;
    std::size_t class_count_ = 0;
};

struct CentroidParams {
    DistanceMetric metric = DistanceMetric::kEuclidean;
};

// one mean vector per class
class NearestCentroidClassifier : public Classifier {
public:
    explicit NearestCentroidClassifier(const CentroidParams& params = {});

    void SetParams(const CentroidParams& params) { params_ = params; }
    const CentroidParams& Params() const { return params_; }

    void Fit(const FeatureMatrix& features, const std::vector<std::size_t>& rows,
             std::size_t class_count, const TrainingContext& context) override;
    Prediction Predict(const float* features, std::size_t count) const override;
    std::string Name() const override { return "Nearest centroid"; }
    bool SupportsInstantParameterChange() const override { return true; }
    std::size_t ModelSizeBytes() const override;
    void Serialise(std::ostream& out) const override;
    bool Deserialise(std::istream& in) override;

    const std::vector<float>& Centroids() const { return centroids_; }

private:
    CentroidParams params_;
    std::vector<float> centroids_;
    std::size_t columns_ = 0;
    std::size_t class_count_ = 0;
};

float Distance(const float* a, const float* b, std::size_t count, DistanceMetric metric);

}
