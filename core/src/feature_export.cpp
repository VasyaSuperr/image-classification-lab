// Feature matrix, labels and folds in a simple binary file.
#include "ic/feature_export.h"

#include "ic/split.h"

#include <cstdint>
#include <fstream>

namespace ic {
namespace {
void WriteU32(std::ostream& out, std::uint32_t value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

}

bool ExportFeatures(const std::filesystem::path& path, const Dataset& dataset,
                    const PreprocessSpec& preprocess, const ExperimentSpec& spec,
                    std::string* error) {
    const auto fail = [error](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };

    if (dataset.Empty()) {
        return fail("no dataset loaded");
    }
    if (spec.feature_kind == FeatureKind::kPca) {
        return fail("PCA is refitted per fold and cannot be exported as one matrix");
    }

    const auto extractor = MakeExtractor(spec.feature_kind, preprocess, spec.hog_cell_size);
    const FeatureMatrix matrix = ExtractAll(dataset, *extractor, spec.thread_count);
    if (matrix.Empty()) {
        return fail("feature extraction produced nothing");
    }

    std::vector<std::int32_t> folds(matrix.rows, -1);
    if (spec.fold_count > 1) {
        const auto partition = StratifiedFolds(matrix.labels, spec.fold_count, spec.seed);
        for (std::size_t fold = 0; fold < partition.size(); ++fold) {
            for (std::size_t row : partition[fold]) {
                folds[row] = static_cast<std::int32_t>(fold);
            }
        }
    } else {
        const Split split = StratifiedSplit(matrix.labels, spec.test_fraction, spec.seed);
        for (std::size_t row : split.test) {
            folds[row] = 0;
        }
    }

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return fail("cannot write " + path.string());
    }

    out.write("ICFM", 4);
    WriteU32(out, 1);
    WriteU32(out, static_cast<std::uint32_t>(matrix.rows));
    WriteU32(out, static_cast<std::uint32_t>(matrix.columns));
    WriteU32(out, static_cast<std::uint32_t>(dataset.ClassCount()));

    out.write(reinterpret_cast<const char*>(folds.data()),
              static_cast<std::streamsize>(folds.size() * sizeof(std::int32_t)));
    out.write(reinterpret_cast<const char*>(matrix.labels.data()),
              static_cast<std::streamsize>(matrix.labels.size() * sizeof(std::int32_t)));
    out.write(reinterpret_cast<const char*>(matrix.data.data()),
              static_cast<std::streamsize>(matrix.data.size() * sizeof(float)));

    WriteU32(out, static_cast<std::uint32_t>(dataset.class_names.size()));
    for (const std::string& name : dataset.class_names) {
        WriteU32(out, static_cast<std::uint32_t>(name.size()));
        out.write(name.data(), static_cast<std::streamsize>(name.size()));
    }

    if (!out.good()) {
        return fail("write failed part way through");
    }
    return true;
}

}
