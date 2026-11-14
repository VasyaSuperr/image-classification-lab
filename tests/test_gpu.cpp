#include "ic/classifier.h"
#include "ic/gpu.h"
#include "ic/cnn.h"
#include "ic/mlp.h"

#include <catch2/catch_approx.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

// Every test below has the same shape: run the operation on the processor, run it on
// the device, and require the two to agree. That is the only claim the GPU section of
// the work makes — the same answer, sooner — and it is the claim that would quietly
// stop being true if a kernel were ever wrong at an edge.
//
// The tolerance is not zero. The device contracts a multiply and an add into one
// instruction that rounds once instead of twice, so the two results differ in the last
// bits even when the summation order is identical, which for the tiled kernels it is.

namespace {

bool NoDevice() { return !ic::GpuStatus().available; }

std::vector<float> RandomVector(std::size_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> distribution(0.0f, 1.0f);
    std::vector<float> values(count);
    for (float& value : values) {
        value = distribution(rng);
    }
    return values;
}

// Reference implementations, written as directly as the definitions allow.

void ReferenceDenseForward(const std::vector<float>& input, std::size_t rows,
                           std::size_t inputs, const std::vector<float>& weights,
                           const std::vector<float>& bias, std::size_t outputs,
                           std::vector<float>& out) {
    out.assign(rows * outputs, 0.0f);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t o = 0; o < outputs; ++o) {
            float sum = bias[o];
            for (std::size_t i = 0; i < inputs; ++i) {
                sum += input[r * inputs + i] * weights[o * inputs + i];
            }
            out[r * outputs + o] = sum;
        }
    }
}

void ReferenceDenseBackward(const std::vector<float>& input, std::size_t rows,
                            std::size_t inputs, const std::vector<float>& weights,
                            const std::vector<float>& delta, std::size_t outputs,
                            std::vector<float>& weight_gradient,
                            std::vector<float>& bias_gradient,
                            std::vector<float>& input_gradient) {
    weight_gradient.assign(outputs * inputs, 0.0f);
    bias_gradient.assign(outputs, 0.0f);
    input_gradient.assign(rows * inputs, 0.0f);

    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t o = 0; o < outputs; ++o) {
            const float d = delta[r * outputs + o];
            bias_gradient[o] += d;
            for (std::size_t i = 0; i < inputs; ++i) {
                weight_gradient[o * inputs + i] += d * input[r * inputs + i];
                input_gradient[r * inputs + i] += d * weights[o * inputs + i];
            }
        }
    }
}

void ReferenceConvForward(const std::vector<float>& input, std::size_t rows, int channels,
                          int size, const std::vector<float>& weights,
                          const std::vector<float>& bias, int filters, int kernel, int pad,
                          std::vector<float>& out) {
    const int out_size = size + 2 * pad - kernel + 1;
    out.assign(rows * static_cast<std::size_t>(filters) * out_size * out_size, 0.0f);

    for (std::size_t r = 0; r < rows; ++r) {
        for (int f = 0; f < filters; ++f) {
            for (int oy = 0; oy < out_size; ++oy) {
                for (int ox = 0; ox < out_size; ++ox) {
                    float sum = bias[static_cast<std::size_t>(f)];
                    for (int c = 0; c < channels; ++c) {
                        for (int ky = 0; ky < kernel; ++ky) {
                            const int iy = oy + ky - pad;
                            if (iy < 0 || iy >= size) {
                                continue;
                            }
                            for (int kx = 0; kx < kernel; ++kx) {
                                const int ix = ox + kx - pad;
                                if (ix < 0 || ix >= size) {
                                    continue;
                                }
                                const std::size_t pixel =
                                    ((r * channels + c) * size + iy) * size + ix;
                                const std::size_t weight =
                                    ((static_cast<std::size_t>(f) * channels + c) * kernel +
                                     ky) *
                                        kernel +
                                    kx;
                                sum += input[pixel] * weights[weight];
                            }
                        }
                    }
                    out[((r * filters + f) * out_size + oy) * out_size + ox] = sum;
                }
            }
        }
    }
}

void ReferenceConvBackward(const std::vector<float>& input, std::size_t rows, int channels,
                           int size, const std::vector<float>& weights,
                           const std::vector<float>& delta, int filters, int kernel, int pad,
                           std::vector<float>& weight_gradient,
                           std::vector<float>& bias_gradient,
                           std::vector<float>& input_gradient) {
    const int out_size = size + 2 * pad - kernel + 1;
    weight_gradient.assign(
        static_cast<std::size_t>(filters) * channels * kernel * kernel, 0.0f);
    bias_gradient.assign(static_cast<std::size_t>(filters), 0.0f);
    input_gradient.assign(rows * static_cast<std::size_t>(channels) * size * size, 0.0f);

    for (std::size_t r = 0; r < rows; ++r) {
        for (int f = 0; f < filters; ++f) {
            for (int oy = 0; oy < out_size; ++oy) {
                for (int ox = 0; ox < out_size; ++ox) {
                    const float d =
                        delta[((r * filters + f) * out_size + oy) * out_size + ox];
                    bias_gradient[static_cast<std::size_t>(f)] += d;
                    for (int c = 0; c < channels; ++c) {
                        for (int ky = 0; ky < kernel; ++ky) {
                            const int iy = oy + ky - pad;
                            if (iy < 0 || iy >= size) {
                                continue;
                            }
                            for (int kx = 0; kx < kernel; ++kx) {
                                const int ix = ox + kx - pad;
                                if (ix < 0 || ix >= size) {
                                    continue;
                                }
                                const std::size_t pixel =
                                    ((r * channels + c) * size + iy) * size + ix;
                                const std::size_t weight =
                                    ((static_cast<std::size_t>(f) * channels + c) * kernel +
                                     ky) *
                                        kernel +
                                    kx;
                                weight_gradient[weight] += d * input[pixel];
                                input_gradient[pixel] += d * weights[weight];
                            }
                        }
                    }
                }
            }
        }
    }
}

// Relative tolerance, because the values in a gradient span several orders of
// magnitude and a fixed epsilon would be either meaningless or unmeetable.
void RequireClose(const std::vector<float>& expected, const std::vector<float>& actual,
                  float tolerance) {
    REQUIRE(expected.size() == actual.size());
    float worst = 0.0f;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const float scale = std::max(1.0f, std::abs(expected[i]));
        worst = std::max(worst, std::abs(expected[i] - actual[i]) / scale);
    }
    CHECK(worst <= tolerance);
}

}  // namespace

TEST_CASE("The GPU reports a usable state either way") {
    const ic::GpuInfo& info = ic::GpuStatus();

    // Whatever the answer, it has to be self-consistent: an available device has a
    // name, an unavailable one has a reason.
    if (info.available) {
        CHECK_FALSE(info.name.empty());
        CHECK(info.compiled);
        CHECK(info.compute_major > 0);
        CHECK(info.memory_bytes > 0);
    } else {
        CHECK_FALSE(info.detail.empty());
    }

    WARN("GPU: " << (info.available ? info.name : std::string("unavailable")) << " ("
                 << info.detail << ")");
}

TEST_CASE("Without a device every operation refuses rather than guessing") {
    if (!NoDevice()) {
        SUCCEED("a device is present, so the refusal path is not the one under test");
        return;
    }

    std::vector<float> out(4, 0.0f);
    const std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
    CHECK_FALSE(ic::GpuDistanceMatrix(data.data(), 2, data.data(), 2, 2,
                                      ic::DistanceMetric::kEuclidean, out.data()));
}

TEST_CASE("The distance matrix matches the processor for every metric") {
    if (NoDevice()) {
        SUCCEED("no device");
        return;
    }

    // Sizes chosen so none of them is a multiple of the 16-wide tile: the tail of a
    // tile is where an indexing mistake shows up and nowhere else.
    const std::size_t queries = 37;
    const std::size_t train = 53;
    const std::size_t columns = 71;

    const std::vector<float> query_data = RandomVector(queries * columns, 3);
    const std::vector<float> train_data = RandomVector(train * columns, 4);

    const ic::DistanceMetric metrics[] = {ic::DistanceMetric::kEuclidean,
                                          ic::DistanceMetric::kManhattan,
                                          ic::DistanceMetric::kCosine};

    for (ic::DistanceMetric metric : metrics) {
        std::vector<float> expected(queries * train, 0.0f);
        for (std::size_t q = 0; q < queries; ++q) {
            for (std::size_t t = 0; t < train; ++t) {
                expected[q * train + t] =
                    ic::Distance(query_data.data() + q * columns,
                                 train_data.data() + t * columns, columns, metric);
            }
        }

        std::vector<float> actual(queries * train, 0.0f);
        REQUIRE(ic::GpuDistanceMatrix(query_data.data(), queries, train_data.data(), train,
                                      columns, metric, actual.data()));

        INFO("metric " << ic::DistanceMetricName(metric));
        RequireClose(expected, actual, 1e-5f);
    }
}

TEST_CASE("k-NN predicts the same labels with and without the device") {
    if (NoDevice()) {
        SUCCEED("no device");
        return;
    }

    const std::size_t rows = 200;
    const std::size_t columns = 64;

    ic::FeatureMatrix matrix;
    matrix.rows = rows;
    matrix.columns = columns;
    matrix.data = RandomVector(rows * columns, 9);
    matrix.labels.resize(rows);

    // Three separated clouds, so the neighbours are decided by real structure rather
    // than by which side of a rounding error a tie fell.
    for (std::size_t r = 0; r < rows; ++r) {
        const int label = static_cast<int>(r % 3);
        matrix.labels[r] = label;
        for (std::size_t c = 0; c < columns; ++c) {
            matrix.data[r * columns + c] += static_cast<float>(label) * 4.0f;
        }
    }

    std::vector<std::size_t> train;
    std::vector<std::size_t> test;
    for (std::size_t r = 0; r < rows; ++r) {
        (r % 4 == 0 ? test : train).push_back(r);
    }

    ic::KnnParams params;
    params.k = 5;
    ic::KnnClassifier classifier(params);
    classifier.Fit(matrix, train, 3, ic::TrainingContext{});

    const bool was_enabled = ic::GpuEnabled();

    ic::SetGpuEnabled(false);
    const std::vector<ic::Prediction> on_cpu =
        classifier.PredictBatch(matrix, test, 4, ic::TrainingContext{});

    ic::SetGpuEnabled(true);
    const std::vector<ic::Prediction> on_gpu =
        classifier.PredictBatch(matrix, test, 4, ic::TrainingContext{});

    ic::SetGpuEnabled(was_enabled);

    REQUIRE(on_cpu.size() == test.size());
    REQUIRE(on_gpu.size() == test.size());
    for (std::size_t i = 0; i < test.size(); ++i) {
        CHECK(on_cpu[i].label == on_gpu[i].label);
    }
}

TEST_CASE("The dense layer matches the processor forwards and backwards") {
    if (NoDevice()) {
        SUCCEED("no device");
        return;
    }

    const std::size_t rows = 29;
    const std::size_t inputs = 43;
    const std::size_t outputs = 19;

    const std::vector<float> input = RandomVector(rows * inputs, 11);
    const std::vector<float> weights = RandomVector(outputs * inputs, 12);
    const std::vector<float> bias = RandomVector(outputs, 13);
    const std::vector<float> delta = RandomVector(rows * outputs, 14);

    std::vector<float> expected_out;
    ReferenceDenseForward(input, rows, inputs, weights, bias, outputs, expected_out);

    std::vector<float> actual_out(rows * outputs, 0.0f);
    REQUIRE(ic::GpuDenseForward(input.data(), rows, inputs, weights.data(), bias.data(),
                                outputs, actual_out.data()));
    RequireClose(expected_out, actual_out, 1e-5f);

    std::vector<float> expected_weight_gradient;
    std::vector<float> expected_bias_gradient;
    std::vector<float> expected_input_gradient;
    ReferenceDenseBackward(input, rows, inputs, weights, delta, outputs,
                           expected_weight_gradient, expected_bias_gradient,
                           expected_input_gradient);

    std::vector<float> weight_gradient(outputs * inputs, 0.0f);
    std::vector<float> bias_gradient(outputs, 0.0f);
    std::vector<float> input_gradient(rows * inputs, 0.0f);
    REQUIRE(ic::GpuDenseBackward(input.data(), rows, inputs, weights.data(), delta.data(),
                                 outputs, weight_gradient.data(), bias_gradient.data(),
                                 input_gradient.data()));

    RequireClose(expected_weight_gradient, weight_gradient, 1e-5f);
    RequireClose(expected_bias_gradient, bias_gradient, 1e-5f);
    RequireClose(expected_input_gradient, input_gradient, 1e-5f);
}

TEST_CASE("The weight gradient accumulates instead of overwriting") {
    if (NoDevice()) {
        SUCCEED("no device");
        return;
    }

    // Two calls with the same delta must give twice one call. The MLP relies on this
    // to sum a gradient over several batches without a buffer of its own.
    const std::size_t rows = 8;
    const std::size_t inputs = 5;
    const std::size_t outputs = 3;

    const std::vector<float> input = RandomVector(rows * inputs, 21);
    const std::vector<float> weights = RandomVector(outputs * inputs, 22);
    const std::vector<float> delta = RandomVector(rows * outputs, 23);

    std::vector<float> once(outputs * inputs, 0.0f);
    std::vector<float> once_bias(outputs, 0.0f);
    REQUIRE(ic::GpuDenseBackward(input.data(), rows, inputs, weights.data(), delta.data(),
                                 outputs, once.data(), once_bias.data(), nullptr));

    std::vector<float> twice(outputs * inputs, 0.0f);
    std::vector<float> twice_bias(outputs, 0.0f);
    REQUIRE(ic::GpuDenseBackward(input.data(), rows, inputs, weights.data(), delta.data(),
                                 outputs, twice.data(), twice_bias.data(), nullptr));
    REQUIRE(ic::GpuDenseBackward(input.data(), rows, inputs, weights.data(), delta.data(),
                                 outputs, twice.data(), twice_bias.data(), nullptr));

    for (std::size_t i = 0; i < once.size(); ++i) {
        CHECK(twice[i] == Catch::Approx(once[i] * 2.0f).margin(1e-4));
    }
    for (std::size_t i = 0; i < once_bias.size(); ++i) {
        CHECK(twice_bias[i] == Catch::Approx(once_bias[i] * 2.0f).margin(1e-4));
    }
}

TEST_CASE("The convolution matches the processor forwards and backwards") {
    if (NoDevice()) {
        SUCCEED("no device");
        return;
    }

    const std::size_t rows = 7;
    const int channels = 3;
    const int size = 23;  // not a multiple of the block, on purpose
    const int filters = 5;
    const int kernel = 3;

    // Both padding modes matter. Zero padding is the plain valid convolution; a pad of
    // half the kernel is what the CNN in this project uses, and it is the one where an
    // off-by-one at the border would go unnoticed because the border is a small part of
    // the image and the error would be small rather than obvious.
    const int pad = GENERATE(0, 1);
    const int out_size = size + 2 * pad - kernel + 1;
    INFO("pad " << pad);

    const std::vector<float> input =
        RandomVector(rows * static_cast<std::size_t>(channels) * size * size, 31);
    const std::vector<float> weights = RandomVector(
        static_cast<std::size_t>(filters) * channels * kernel * kernel, 32);
    const std::vector<float> bias = RandomVector(static_cast<std::size_t>(filters), 33);
    const std::vector<float> delta =
        RandomVector(rows * static_cast<std::size_t>(filters) * out_size * out_size, 34);

    std::vector<float> expected_out;
    ReferenceConvForward(input, rows, channels, size, weights, bias, filters, kernel, pad,
                         expected_out);

    std::vector<float> actual_out(expected_out.size(), 0.0f);
    REQUIRE(ic::GpuConvForward(input.data(), rows, channels, size, weights.data(),
                               bias.data(), filters, kernel, pad, actual_out.data()));
    RequireClose(expected_out, actual_out, 1e-5f);

    std::vector<float> expected_weight_gradient;
    std::vector<float> expected_bias_gradient;
    std::vector<float> expected_input_gradient;
    ReferenceConvBackward(input, rows, channels, size, weights, delta, filters, kernel, pad,
                          expected_weight_gradient, expected_bias_gradient,
                          expected_input_gradient);

    std::vector<float> weight_gradient(expected_weight_gradient.size(), 0.0f);
    std::vector<float> bias_gradient(expected_bias_gradient.size(), 0.0f);
    std::vector<float> input_gradient(expected_input_gradient.size(), 0.0f);
    REQUIRE(ic::GpuConvBackward(input.data(), rows, channels, size, weights.data(),
                                delta.data(), filters, kernel, pad, weight_gradient.data(),
                                bias_gradient.data(), input_gradient.data()));

    // The device reduces a sum as a tree while the reference walks it in order, so the
    // gradients are held to a looser bound than the forward pass.
    RequireClose(expected_weight_gradient, weight_gradient, 1e-4f);
    RequireClose(expected_bias_gradient, bias_gradient, 1e-4f);
    RequireClose(expected_input_gradient, input_gradient, 1e-5f);
}

TEST_CASE("The MLP gradient is the same on both paths") {
    if (NoDevice()) {
        SUCCEED("no device");
        return;
    }

    // This is the test the whole GPU section rests on. The processor walks the batch
    // one row at a time; the device does every row of a layer in one pass. If those
    // ever disagreed, training would quietly converge somewhere else and nothing else
    // in the suite would notice.
    const std::size_t rows = 40;
    const std::size_t columns = 25;
    const std::size_t classes = 4;

    ic::FeatureMatrix matrix;
    matrix.rows = rows;
    matrix.columns = columns;
    matrix.data = RandomVector(rows * columns, 51);
    matrix.labels.resize(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        matrix.labels[r] = static_cast<int>(r % classes);
    }

    std::vector<std::size_t> batch(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        batch[r] = r;
    }

    ic::MlpParams params;
    params.hidden_layers = {12, 8};
    params.activation = ic::Activation::kTanh;
    ic::MlpClassifier classifier(params);
    classifier.Build(columns, classes);

    const bool was_enabled = ic::GpuEnabled();

    ic::SetGpuEnabled(false);
    std::vector<ic::MlpClassifier::Layer> cpu_gradients;
    const float cpu_loss = classifier.LossAndGradient(matrix, batch, cpu_gradients);

    ic::SetGpuEnabled(true);
    std::vector<ic::MlpClassifier::Layer> gpu_gradients;
    const float gpu_loss = classifier.LossAndGradient(matrix, batch, gpu_gradients);

    ic::SetGpuEnabled(was_enabled);

    CHECK(gpu_loss == Catch::Approx(cpu_loss).epsilon(1e-4));
    REQUIRE(cpu_gradients.size() == gpu_gradients.size());
    for (std::size_t i = 0; i < cpu_gradients.size(); ++i) {
        INFO("layer " << i);
        RequireClose(cpu_gradients[i].weights, gpu_gradients[i].weights, 1e-4f);
        RequireClose(cpu_gradients[i].bias, gpu_gradients[i].bias, 1e-4f);
    }
}

TEST_CASE("The CNN gradient is the same on both paths") {
    if (NoDevice()) {
        SUCCEED("no device");
        return;
    }

    // The convolution is where the two implementations differ most: the processor
    // walks one image at a time with a bounds test inside the innermost loop, the
    // device does every image of a layer at once. Padding, pooling and the routing of
    // the gradient back through the pooled maximum all have to line up for these to
    // agree.
    const int size = 16;
    const int channels = 3;
    const std::size_t columns = static_cast<std::size_t>(channels) * size * size;
    const std::size_t rows = 12;
    const std::size_t classes = 3;

    ic::FeatureMatrix matrix;
    matrix.rows = rows;
    matrix.columns = columns;
    matrix.data = RandomVector(rows * columns, 61);
    matrix.labels.resize(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        matrix.labels[r] = static_cast<int>(r % classes);
    }

    std::vector<std::size_t> batch(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        batch[r] = r;
    }

    ic::CnnParams params;
    params.input_size = size;
    params.input_channels = channels;
    params.filters_first = 4;
    params.filters_second = 6;
    ic::CnnClassifier classifier(params);
    classifier.Build(classes);

    const bool was_enabled = ic::GpuEnabled();

    ic::SetGpuEnabled(false);
    ic::CnnClassifier::Gradients on_cpu;
    const float cpu_loss = classifier.LossAndGradient(matrix, batch, on_cpu);

    ic::SetGpuEnabled(true);
    ic::CnnClassifier::Gradients on_gpu;
    const float gpu_loss = classifier.LossAndGradient(matrix, batch, on_gpu);

    ic::SetGpuEnabled(was_enabled);

    CHECK(gpu_loss == Catch::Approx(cpu_loss).epsilon(1e-4));
    RequireClose(on_cpu.first.weights, on_gpu.first.weights, 1e-4f);
    RequireClose(on_cpu.first.bias, on_gpu.first.bias, 1e-4f);
    RequireClose(on_cpu.second.weights, on_gpu.second.weights, 1e-4f);
    RequireClose(on_cpu.second.bias, on_gpu.second.bias, 1e-4f);
    REQUIRE_FALSE(on_cpu.hidden.weights.empty());  // the defaults include the hidden layer
    RequireClose(on_cpu.hidden.weights, on_gpu.hidden.weights, 1e-4f);
    RequireClose(on_cpu.hidden.bias, on_gpu.hidden.bias, 1e-4f);
    RequireClose(on_cpu.dense.weights, on_gpu.dense.weights, 1e-4f);
    RequireClose(on_cpu.dense.bias, on_gpu.dense.bias, 1e-4f);
}

TEST_CASE("Turning the device off leaves it off") {
    const bool was_enabled = ic::GpuEnabled();

    ic::SetGpuEnabled(false);
    CHECK_FALSE(ic::GpuEnabled());

    ic::SetGpuEnabled(true);
    CHECK(ic::GpuEnabled() == ic::GpuStatus().available);

    ic::SetGpuEnabled(was_enabled);
}
