// Model files: binary weights and a JSON manifest.
#include "ic/model_io.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace ic {
namespace {
std::string Escape(const std::string& text) {
    std::string escaped;
    escaped.reserve(text.size());
    for (char c : text) {
        if (c == '"' || c == '\\') {
            escaped.push_back('\\');
        }
        escaped.push_back(c);
    }
    return escaped;
}

std::string FindValue(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const std::size_t at = text.find(needle);
    if (at == std::string::npos) {
        return {};
    }

    std::size_t colon = text.find(':', at + needle.size());
    if (colon == std::string::npos) {
        return {};
    }
    ++colon;

    while (colon < text.size() && std::isspace(static_cast<unsigned char>(text[colon]))) {
        ++colon;
    }
    if (colon >= text.size()) {
        return {};
    }

    if (text[colon] == '"') {
        const std::size_t end = text.find('"', colon + 1);
        return end == std::string::npos ? std::string{}
                                        : text.substr(colon + 1, end - colon - 1);
    }

    const std::size_t end = text.find_first_of(",}\n", colon);
    return text.substr(colon, end == std::string::npos ? std::string::npos : end - colon);
}

std::vector<std::string> FindArray(const std::string& text, const std::string& key) {
    std::vector<std::string> values;

    const std::string needle = "\"" + key + "\"";
    const std::size_t at = text.find(needle);
    if (at == std::string::npos) {
        return values;
    }

    const std::size_t open = text.find('[', at);
    const std::size_t close = text.find(']', open);
    if (open == std::string::npos || close == std::string::npos) {
        return values;
    }

    std::size_t cursor = open;
    while (true) {
        const std::size_t start = text.find('"', cursor);
        if (start == std::string::npos || start > close) {
            break;
        }
        const std::size_t end = text.find('"', start + 1);
        if (end == std::string::npos || end > close) {
            break;
        }
        values.push_back(text.substr(start + 1, end - start - 1));
        cursor = end + 1;
    }

    return values;
}

std::string Timestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm parts{};
#ifdef _WIN32
    localtime_s(&parts, &now);
#else
    localtime_r(&now, &parts);
#endif

    std::ostringstream out;
    out << std::put_time(&parts, "%Y-%m-%d %H:%M");
    return out.str();
}

}

std::string ToJson(const ModelManifest& manifest) {
    std::ostringstream out;
    out << "{\n";
    out << "  \"name\": \"" << Escape(manifest.name) << "\",\n";
    out << "  \"classifier\": \"" << Escape(manifest.classifier) << "\",\n";
    out << "  \"features\": \"" << Escape(manifest.features) << "\",\n";
    out << "  \"dataset\": \"" << Escape(manifest.dataset) << "\",\n";
    out << "  \"accuracy\": " << manifest.accuracy << ",\n";
    out << "  \"macro_f1\": " << manifest.macro_f1 << ",\n";
    out << "  \"input_size\": " << manifest.input_size << ",\n";
    out << "  \"grayscale\": " << (manifest.grayscale ? "true" : "false") << ",\n";
    out << "  \"equalize\": " << (manifest.equalize ? "true" : "false") << ",\n";
    out << "  \"feature_count\": " << manifest.feature_count << ",\n";
    out << "  \"created\": \"" << Escape(manifest.created) << "\",\n";
    out << "  \"weights_file\": \"" << Escape(manifest.weights_file) << "\",\n";
    out << "  \"weights_bytes\": " << manifest.weights_bytes << ",\n";
    out << "  \"extractor_file\": \"" << Escape(manifest.extractor_file) << "\",\n";
    out << "  \"classes\": [";
    for (std::size_t i = 0; i < manifest.class_names.size(); ++i) {
        out << (i == 0 ? "" : ", ") << "\"" << Escape(manifest.class_names[i]) << "\"";
    }
    out << "]\n}\n";
    return out.str();
}

bool FromJson(const std::string& text, ModelManifest& manifest) {
    manifest.name = FindValue(text, "name");
    manifest.classifier = FindValue(text, "classifier");
    manifest.features = FindValue(text, "features");
    manifest.dataset = FindValue(text, "dataset");
    manifest.created = FindValue(text, "created");
    manifest.weights_file = FindValue(text, "weights_file");
    manifest.extractor_file = FindValue(text, "extractor_file");
    manifest.class_names = FindArray(text, "classes");

    const auto to_float = [](const std::string& value, float fallback) {
        try {
            return value.empty() ? fallback : std::stof(value);
        } catch (const std::exception&) {
            return fallback;
        }
    };
    const auto to_size = [](const std::string& value, std::size_t fallback) {
        try {
            return value.empty() ? fallback
                                 : static_cast<std::size_t>(std::stoull(value));
        } catch (const std::exception&) {
            return fallback;
        }
    };

    manifest.accuracy = to_float(FindValue(text, "accuracy"), 0.0f);
    manifest.macro_f1 = to_float(FindValue(text, "macro_f1"), 0.0f);
    manifest.input_size = static_cast<int>(to_size(FindValue(text, "input_size"), 32));
    manifest.grayscale = FindValue(text, "grayscale") == "true";
    manifest.equalize = FindValue(text, "equalize") == "true";
    manifest.feature_count = to_size(FindValue(text, "feature_count"), 0);
    manifest.weights_bytes = to_size(FindValue(text, "weights_bytes"), 0);

    return !manifest.classifier.empty();
}

ClassifierKind ClassifierKindFromName(const std::string& name, bool* found) {
    for (ClassifierKind kind : kAllClassifierKinds) {
        if (name == ClassifierKindName(kind)) {
            if (found != nullptr) {
                *found = true;
            }
            return kind;
        }
    }
    if (found != nullptr) {
        *found = false;
    }
    return ClassifierKind::kKnn;
}

FeatureKind FeatureKindFromName(const std::string& name, bool* found) {
    for (FeatureKind kind : kAllFeatureKinds) {
        if (name == FeatureKindName(kind)) {
            if (found != nullptr) {
                *found = true;
            }
            return kind;
        }
    }
    if (found != nullptr) {
        *found = false;
    }
    return FeatureKind::kRawPixels;
}

PreprocessSpec ManifestPreprocess(const ModelManifest& manifest) {
    PreprocessSpec preprocess;
    preprocess.size = manifest.input_size;
    preprocess.grayscale = manifest.grayscale;
    preprocess.equalize = manifest.equalize;
    return preprocess;
}

bool SaveModel(const std::filesystem::path& directory, const std::string& name,
               const Classifier& classifier, ModelManifest manifest, std::string* error,
               const FeatureExtractor* extractor) {
    const auto fail = [error](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };

    if (name.empty()) {
        return fail("model name is empty");
    }

    std::error_code ec;
    std::filesystem::create_directories(directory, ec);

    const std::filesystem::path weights_path = directory / (name + ".bin");
    const std::filesystem::path manifest_path = directory / (name + ".json");

    {
        std::ofstream weights(weights_path, std::ios::binary);
        if (!weights) {
            return fail("cannot write " + weights_path.string());
        }
        classifier.Serialise(weights);
    }

    manifest.extractor_file.clear();
    if (extractor != nullptr && extractor->RequiresFit()) {
        const std::filesystem::path extractor_path = directory / (name + ".features.bin");
        std::ofstream state(extractor_path, std::ios::binary);
        if (!state) {
            return fail("cannot write " + extractor_path.string());
        }
        extractor->Serialise(state);
        manifest.extractor_file = name + ".features.bin";
    }

    manifest.name = name;
    manifest.weights_file = name + ".bin";
    manifest.weights_bytes =
        static_cast<std::size_t>(std::filesystem::file_size(weights_path, ec));
    if (manifest.created.empty()) {
        manifest.created = Timestamp();
    }

    std::ofstream out(manifest_path);
    if (!out) {
        return fail("cannot write " + manifest_path.string());
    }
    out << ToJson(manifest);

    return true;
}

std::vector<SavedModel> ListModels(const std::filesystem::path& directory) {
    std::vector<SavedModel> models;

    std::error_code ec;
    if (!std::filesystem::is_directory(directory, ec)) {
        return models;
    }

    for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".json") {
            continue;
        }

        std::ifstream in(entry.path());
        if (!in) {
            continue;
        }
        const std::string text((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());

        SavedModel model;
        if (!FromJson(text, model.manifest)) {
            continue;
        }
        model.manifest_path = entry.path();
        models.push_back(std::move(model));
    }

    std::sort(models.begin(), models.end(), [](const SavedModel& a, const SavedModel& b) {
        return a.manifest.created > b.manifest.created;
    });

    return models;
}

// a PCA model needs its saved basis
bool LoadModel(const std::filesystem::path& manifest_path, ModelManifest& manifest,
               std::unique_ptr<Classifier>& classifier, std::string* error,
               std::unique_ptr<FeatureExtractor>* extractor) {
    const auto fail = [error](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };

    std::ifstream in(manifest_path);
    if (!in) {
        return fail("cannot open " + manifest_path.string());
    }

    const std::string text((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    if (!FromJson(text, manifest)) {
        return fail("manifest is not readable");
    }

    bool known = false;
    const ClassifierKind kind = ClassifierKindFromName(manifest.classifier, &known);
    if (!known) {
        return fail("unknown classifier: " + manifest.classifier);
    }

    ExperimentSpec spec;
    spec.classifier_kind = kind;
    classifier = MakeClassifier(spec);

    const std::filesystem::path weights_path =
        manifest_path.parent_path() / manifest.weights_file;
    std::ifstream weights(weights_path, std::ios::binary);
    if (!weights) {
        return fail("cannot open " + weights_path.string());
    }

    if (!classifier->Deserialise(weights)) {
        return fail("weights file is truncated or corrupt");
    }

    if (extractor == nullptr) {
        return true;
    }

    bool known_features = false;
    const FeatureKind feature_kind = FeatureKindFromName(manifest.features, &known_features);
    if (!known_features) {
        return fail("unknown representation: " + manifest.features);
    }

    std::unique_ptr<FeatureExtractor> restored =
        MakeExtractor(feature_kind, ManifestPreprocess(manifest));
    if (restored->RequiresFit()) {
        if (manifest.extractor_file.empty()) {
            return fail(manifest.features + " state was not saved with this model");
        }
        const std::filesystem::path state_path =
            manifest_path.parent_path() / manifest.extractor_file;
        std::ifstream state(state_path, std::ios::binary);
        if (!state) {
            return fail("cannot open " + state_path.string());
        }
        if (!restored->Deserialise(state)) {
            return fail(manifest.features + " state is truncated or does not match the model");
        }
    }

    *extractor = std::move(restored);
    return true;
}

bool DeleteModel(const SavedModel& model, std::string* error) {
    std::error_code ec;

    const std::filesystem::path weights =
        model.manifest_path.parent_path() / model.manifest.weights_file;
    std::filesystem::remove(weights, ec);
    if (!ec && !model.manifest.extractor_file.empty()) {
        std::filesystem::remove(
            model.manifest_path.parent_path() / model.manifest.extractor_file, ec);
    }
    if (!ec) {
        std::filesystem::remove(model.manifest_path, ec);
    }

    if (ec && error != nullptr) {
        *error = ec.message();
    }
    return !ec;
}

}
