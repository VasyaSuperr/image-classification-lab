// Help texts for classifiers, features and parameters, in two languages.
#pragma once

#include "ic/experiment.h"

#include <span>
#include <string>

namespace ic {
enum class Language {
    kEnglish,
    kUkrainian,
};

struct Text {
    const char* english = "";
    const char* ukrainian = "";

    const char* Get(Language language) const {
        return language == Language::kUkrainian ? ukrainian : english;
    }
};

// what a parameter is and which way to turn it
struct ParameterInfo {
    const char* id = "";
    const char* label = "";
    Text meaning;
    Text effect;
};

struct ClassifierInfo {
    ClassifierKind kind = ClassifierKind::kKnn;
    Text idea;
    Text training;
    Text strengths;
    Text weaknesses;
    std::span<const ParameterInfo> parameters;
};

struct FeatureInfo {
    FeatureKind kind = FeatureKind::kRawPixels;
    Text idea;
    Text when;
};

const ClassifierInfo& Describe(ClassifierKind kind);
const FeatureInfo& Describe(FeatureKind kind);

std::span<const ParameterInfo> RunParameters();

const ParameterInfo* FindParameter(const std::string& id);

// everything about the current choice as one text
std::string ReferenceText(ClassifierKind classifier, FeatureKind features, Language language);

}
