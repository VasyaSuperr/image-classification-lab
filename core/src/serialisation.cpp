// Writing and reading every model as binary.
#include "ic/classifier.h"
#include "ic/cnn.h"
#include "ic/mlp.h"
#include "ic/naive_bayes.h"
#include "ic/softmax.h"
#include "ic/svm.h"
#include "ic/tree.h"

#include <istream>
#include <ostream>

namespace ic {
namespace {
void WriteRaw(std::ostream& out, const void* data, std::size_t bytes) {
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

bool ReadRaw(std::istream& in, void* data, std::size_t bytes) {
    in.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
    return in.good() || in.eof();
}

void WriteInt(std::ostream& out, int value) {
    WriteScalar(out, static_cast<std::uint64_t>(static_cast<std::int64_t>(value)));
}

bool ReadInt(std::istream& in, int& value) {
    std::uint64_t raw = 0;
    if (!ReadScalar(in, raw)) {
        return false;
    }
    value = static_cast<int>(static_cast<std::int64_t>(raw));
    return true;
}

void WriteBool(std::ostream& out, bool value) {
    WriteScalar(out, static_cast<std::uint64_t>(value ? 1 : 0));
}

bool ReadBool(std::istream& in, bool& value) {
    std::uint64_t raw = 0;
    if (!ReadScalar(in, raw)) {
        return false;
    }
    value = raw != 0;
    return true;
}

}

void WriteScalar(std::ostream& out, std::uint64_t value) {
    WriteRaw(out, &value, sizeof(value));
}

void WriteScalar(std::ostream& out, float value) {
    WriteRaw(out, &value, sizeof(value));
}

void WriteFloats(std::ostream& out, const std::vector<float>& values) {
    WriteScalar(out, static_cast<std::uint64_t>(values.size()));
    if (!values.empty()) {
        WriteRaw(out, values.data(), values.size() * sizeof(float));
    }
}

void WriteInts(std::ostream& out, const std::vector<int>& values) {
    WriteScalar(out, static_cast<std::uint64_t>(values.size()));
    if (!values.empty()) {
        WriteRaw(out, values.data(), values.size() * sizeof(int));
    }
}

bool ReadScalar(std::istream& in, std::uint64_t& value) {
    return ReadRaw(in, &value, sizeof(value)) && !in.fail();
}

bool ReadScalar(std::istream& in, float& value) {
    return ReadRaw(in, &value, sizeof(value)) && !in.fail();
}

bool ReadFloats(std::istream& in, std::vector<float>& values) {
    std::uint64_t count = 0;
    if (!ReadScalar(in, count)) {
        return false;
    }
    values.assign(static_cast<std::size_t>(count), 0.0f);
    if (count == 0) {
        return true;
    }
    return ReadRaw(in, values.data(), values.size() * sizeof(float)) && !in.fail();
}

bool ReadInts(std::istream& in, std::vector<int>& values) {
    std::uint64_t count = 0;
    if (!ReadScalar(in, count)) {
        return false;
    }
    values.assign(static_cast<std::size_t>(count), 0);
    if (count == 0) {
        return true;
    }
    return ReadRaw(in, values.data(), values.size() * sizeof(int)) && !in.fail();
}

void KnnClassifier::Serialise(std::ostream& out) const {
    WriteInt(out, params_.k);
    WriteInt(out, static_cast<int>(params_.metric));
    WriteBool(out, params_.distance_weighted);
    WriteScalar(out, static_cast<std::uint64_t>(columns_));
    WriteScalar(out, static_cast<std::uint64_t>(class_count_));
    WriteFloats(out, data_);
    WriteInts(out, labels_);
}

bool KnnClassifier::Deserialise(std::istream& in) {
    int metric = 0;
    std::uint64_t columns = 0;
    std::uint64_t classes = 0;

    if (!ReadInt(in, params_.k) || !ReadInt(in, metric) ||
        !ReadBool(in, params_.distance_weighted) || !ReadScalar(in, columns) ||
        !ReadScalar(in, classes) || !ReadFloats(in, data_) || !ReadInts(in, labels_)) {
        return false;
    }

    params_.metric = static_cast<DistanceMetric>(metric);
    columns_ = static_cast<std::size_t>(columns);
    class_count_ = static_cast<std::size_t>(classes);
    return true;
}

void NearestCentroidClassifier::Serialise(std::ostream& out) const {
    WriteInt(out, static_cast<int>(params_.metric));
    WriteScalar(out, static_cast<std::uint64_t>(columns_));
    WriteScalar(out, static_cast<std::uint64_t>(class_count_));
    WriteFloats(out, centroids_);
}

bool NearestCentroidClassifier::Deserialise(std::istream& in) {
    int metric = 0;
    std::uint64_t columns = 0;
    std::uint64_t classes = 0;

    if (!ReadInt(in, metric) || !ReadScalar(in, columns) || !ReadScalar(in, classes) ||
        !ReadFloats(in, centroids_)) {
        return false;
    }

    params_.metric = static_cast<DistanceMetric>(metric);
    columns_ = static_cast<std::size_t>(columns);
    class_count_ = static_cast<std::size_t>(classes);
    return true;
}

void NaiveBayesClassifier::Serialise(std::ostream& out) const {
    WriteScalar(out, params_.variance_smoothing);
    WriteScalar(out, static_cast<std::uint64_t>(columns_));
    WriteScalar(out, static_cast<std::uint64_t>(class_count_));
    WriteFloats(out, means_);
    WriteFloats(out, variances_);
    WriteFloats(out, log_priors_);
}

bool NaiveBayesClassifier::Deserialise(std::istream& in) {
    std::uint64_t columns = 0;
    std::uint64_t classes = 0;

    if (!ReadScalar(in, params_.variance_smoothing) || !ReadScalar(in, columns) ||
        !ReadScalar(in, classes) || !ReadFloats(in, means_) || !ReadFloats(in, variances_) ||
        !ReadFloats(in, log_priors_)) {
        return false;
    }

    columns_ = static_cast<std::size_t>(columns);
    class_count_ = static_cast<std::size_t>(classes);
    return true;
}

void SoftmaxClassifier::Serialise(std::ostream& out) const {
    WriteScalar(out, params_.learning_rate);
    WriteInt(out, params_.epochs);
    WriteInt(out, params_.batch_size);
    WriteScalar(out, params_.l2);
    WriteScalar(out, static_cast<std::uint64_t>(columns_));
    WriteScalar(out, static_cast<std::uint64_t>(class_count_));
    WriteFloats(out, weights_);
    WriteFloats(out, bias_);
    WriteFloats(out, loss_history_);
}

bool SoftmaxClassifier::Deserialise(std::istream& in) {
    std::uint64_t columns = 0;
    std::uint64_t classes = 0;

    if (!ReadScalar(in, params_.learning_rate) || !ReadInt(in, params_.epochs) ||
        !ReadInt(in, params_.batch_size) || !ReadScalar(in, params_.l2) ||
        !ReadScalar(in, columns) || !ReadScalar(in, classes) || !ReadFloats(in, weights_) ||
        !ReadFloats(in, bias_) || !ReadFloats(in, loss_history_)) {
        return false;
    }

    columns_ = static_cast<std::size_t>(columns);
    class_count_ = static_cast<std::size_t>(classes);
    return true;
}

void SvmClassifier::Serialise(std::ostream& out) const {
    WriteScalar(out, params_.c);
    WriteScalar(out, params_.learning_rate);
    WriteInt(out, params_.epochs);
    WriteInt(out, params_.batch_size);
    WriteScalar(out, static_cast<std::uint64_t>(columns_));
    WriteScalar(out, static_cast<std::uint64_t>(class_count_));
    WriteFloats(out, weights_);
    WriteFloats(out, bias_);
    WriteFloats(out, loss_history_);
}

bool SvmClassifier::Deserialise(std::istream& in) {
    std::uint64_t columns = 0;
    std::uint64_t classes = 0;

    if (!ReadScalar(in, params_.c) || !ReadScalar(in, params_.learning_rate) ||
        !ReadInt(in, params_.epochs) || !ReadInt(in, params_.batch_size) ||
        !ReadScalar(in, columns) || !ReadScalar(in, classes) || !ReadFloats(in, weights_) ||
        !ReadFloats(in, bias_) || !ReadFloats(in, loss_history_)) {
        return false;
    }

    columns_ = static_cast<std::size_t>(columns);
    class_count_ = static_cast<std::size_t>(classes);
    return true;
}

void MlpClassifier::Serialise(std::ostream& out) const {
    WriteInt(out, static_cast<int>(params_.activation));
    WriteScalar(out, params_.learning_rate);
    WriteInt(out, params_.epochs);
    WriteInt(out, params_.batch_size);
    WriteScalar(out, params_.l2);
    WriteScalar(out, static_cast<std::uint64_t>(columns_));
    WriteScalar(out, static_cast<std::uint64_t>(class_count_));

    WriteScalar(out, static_cast<std::uint64_t>(params_.hidden_layers.size()));
    for (int hidden : params_.hidden_layers) {
        WriteInt(out, hidden);
    }

    WriteScalar(out, static_cast<std::uint64_t>(layers_.size()));
    for (const Layer& layer : layers_) {
        WriteScalar(out, static_cast<std::uint64_t>(layer.inputs));
        WriteScalar(out, static_cast<std::uint64_t>(layer.outputs));
        WriteFloats(out, layer.weights);
        WriteFloats(out, layer.bias);
    }

    WriteFloats(out, loss_history_);
}

bool MlpClassifier::Deserialise(std::istream& in) {
    int activation = 0;
    std::uint64_t columns = 0;
    std::uint64_t classes = 0;
    std::uint64_t hidden_count = 0;
    std::uint64_t layer_count = 0;

    if (!ReadInt(in, activation) || !ReadScalar(in, params_.learning_rate) ||
        !ReadInt(in, params_.epochs) || !ReadInt(in, params_.batch_size) ||
        !ReadScalar(in, params_.l2) || !ReadScalar(in, columns) || !ReadScalar(in, classes) ||
        !ReadScalar(in, hidden_count)) {
        return false;
    }

    params_.activation = static_cast<Activation>(activation);
    params_.hidden_layers.clear();
    for (std::uint64_t i = 0; i < hidden_count; ++i) {
        int hidden = 0;
        if (!ReadInt(in, hidden)) {
            return false;
        }
        params_.hidden_layers.push_back(hidden);
    }

    if (!ReadScalar(in, layer_count)) {
        return false;
    }

    layers_.clear();
    for (std::uint64_t i = 0; i < layer_count; ++i) {
        Layer layer;
        std::uint64_t inputs = 0;
        std::uint64_t outputs = 0;
        if (!ReadScalar(in, inputs) || !ReadScalar(in, outputs) ||
            !ReadFloats(in, layer.weights) || !ReadFloats(in, layer.bias)) {
            return false;
        }
        layer.inputs = static_cast<std::size_t>(inputs);
        layer.outputs = static_cast<std::size_t>(outputs);
        layers_.push_back(std::move(layer));
    }

    columns_ = static_cast<std::size_t>(columns);
    class_count_ = static_cast<std::size_t>(classes);
    return ReadFloats(in, loss_history_);
}

void DecisionTreeClassifier::Serialise(std::ostream& out) const {
    WriteInt(out, params_.max_depth);
    WriteInt(out, params_.min_samples_leaf);
    WriteInt(out, static_cast<int>(params_.criterion));
    WriteInt(out, params_.features_per_split);
    WriteScalar(out, static_cast<std::uint64_t>(columns_));
    WriteScalar(out, static_cast<std::uint64_t>(class_count_));

    WriteScalar(out, static_cast<std::uint64_t>(nodes_.size()));
    for (const Node& node : nodes_) {
        WriteInt(out, node.feature);
        WriteScalar(out, node.threshold);
        WriteInt(out, node.left);
        WriteInt(out, node.right);
        WriteFloats(out, node.distribution);
    }
}

bool DecisionTreeClassifier::Deserialise(std::istream& in) {
    int criterion = 0;
    std::uint64_t columns = 0;
    std::uint64_t classes = 0;
    std::uint64_t node_count = 0;

    if (!ReadInt(in, params_.max_depth) || !ReadInt(in, params_.min_samples_leaf) ||
        !ReadInt(in, criterion) || !ReadInt(in, params_.features_per_split) ||
        !ReadScalar(in, columns) || !ReadScalar(in, classes) || !ReadScalar(in, node_count)) {
        return false;
    }

    params_.criterion = static_cast<SplitCriterion>(criterion);
    columns_ = static_cast<std::size_t>(columns);
    class_count_ = static_cast<std::size_t>(classes);

    nodes_.clear();
    for (std::uint64_t i = 0; i < node_count; ++i) {
        Node node;
        if (!ReadInt(in, node.feature) || !ReadScalar(in, node.threshold) ||
            !ReadInt(in, node.left) || !ReadInt(in, node.right) ||
            !ReadFloats(in, node.distribution)) {
            return false;
        }
        nodes_.push_back(std::move(node));
    }

    return true;
}

void RandomForestClassifier::Serialise(std::ostream& out) const {
    WriteInt(out, params_.tree_count);
    WriteScalar(out, params_.sample_fraction);
    WriteScalar(out, static_cast<std::uint64_t>(class_count_));
    WriteScalar(out, static_cast<std::uint64_t>(trees_.size()));

    for (const DecisionTreeClassifier& tree : trees_) {
        tree.Serialise(out);
    }
}

bool RandomForestClassifier::Deserialise(std::istream& in) {
    std::uint64_t classes = 0;
    std::uint64_t tree_count = 0;

    if (!ReadInt(in, params_.tree_count) || !ReadScalar(in, params_.sample_fraction) ||
        !ReadScalar(in, classes) || !ReadScalar(in, tree_count)) {
        return false;
    }

    class_count_ = static_cast<std::size_t>(classes);
    trees_.clear();
    for (std::uint64_t i = 0; i < tree_count; ++i) {
        DecisionTreeClassifier tree;
        if (!tree.Deserialise(in)) {
            return false;
        }
        trees_.push_back(std::move(tree));
    }

    return true;
}

void CnnClassifier::Serialise(std::ostream& out) const {
    WriteInt(out, params_.filters_first);
    WriteInt(out, params_.filters_second);
    WriteInt(out, params_.kernel);
    WriteScalar(out, params_.learning_rate);
    WriteInt(out, params_.epochs);
    WriteInt(out, params_.batch_size);
    WriteScalar(out, params_.l2);
    WriteInt(out, params_.input_size);
    WriteInt(out, params_.input_channels);
    WriteScalar(out, static_cast<std::uint64_t>(class_count_));
    WriteInt(out, first_size_);
    WriteInt(out, second_size_);

    const auto write_conv = [&out](const CnnClassifier::ConvLayer& layer) {
        WriteInt(out, layer.filters);
        WriteInt(out, layer.in_channels);
        WriteInt(out, layer.kernel);
        WriteFloats(out, layer.weights);
        WriteFloats(out, layer.bias);
    };

    write_conv(first_);
    write_conv(second_);

    const auto write_dense = [&out](const CnnClassifier::DenseLayer& layer) {
        WriteScalar(out, static_cast<std::uint64_t>(layer.inputs));
        WriteScalar(out, static_cast<std::uint64_t>(layer.outputs));
        WriteFloats(out, layer.weights);
        WriteFloats(out, layer.bias);
    };

    write_dense(hidden_);
    write_dense(dense_);
    WriteFloats(out, loss_history_);
}

bool CnnClassifier::Deserialise(std::istream& in) {
    std::uint64_t classes = 0;

    if (!ReadInt(in, params_.filters_first) || !ReadInt(in, params_.filters_second) ||
        !ReadInt(in, params_.kernel) || !ReadScalar(in, params_.learning_rate) ||
        !ReadInt(in, params_.epochs) || !ReadInt(in, params_.batch_size) ||
        !ReadScalar(in, params_.l2) || !ReadInt(in, params_.input_size) ||
        !ReadInt(in, params_.input_channels) || !ReadScalar(in, classes) ||
        !ReadInt(in, first_size_) || !ReadInt(in, second_size_)) {
        return false;
    }
    class_count_ = static_cast<std::size_t>(classes);

    const auto read_conv = [&in](CnnClassifier::ConvLayer& layer) {
        return ReadInt(in, layer.filters) && ReadInt(in, layer.in_channels) &&
               ReadInt(in, layer.kernel) && ReadFloats(in, layer.weights) &&
               ReadFloats(in, layer.bias);
    };

    if (!read_conv(first_) || !read_conv(second_)) {
        return false;
    }

    const auto read_dense = [&in](CnnClassifier::DenseLayer& layer) {
        std::uint64_t inputs = 0;
        std::uint64_t outputs = 0;
        if (!ReadScalar(in, inputs) || !ReadScalar(in, outputs) ||
            !ReadFloats(in, layer.weights) || !ReadFloats(in, layer.bias)) {
            return false;
        }
        layer.inputs = static_cast<std::size_t>(inputs);
        layer.outputs = static_cast<std::size_t>(outputs);
        return layer.weights.size() == layer.inputs * layer.outputs &&
               layer.bias.size() == layer.outputs;
    };

    if (!read_dense(hidden_) || !read_dense(dense_)) {
        return false;
    }
    params_.hidden = static_cast<int>(hidden_.outputs);

    return ReadFloats(in, loss_history_);
}

}
