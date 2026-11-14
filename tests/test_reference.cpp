#include "ic/reference.h"
#include "ic/sweep.h"

#include <catch2/catch_test_macros.hpp>

#include <cstring>
#include <set>
#include <string>

namespace {

bool Filled(const ic::Text& text) {
    return std::strlen(text.english) > 0 && std::strlen(text.ukrainian) > 0;
}

}  // namespace

TEST_CASE("Every classifier and representation has a reference entry in both languages") {
    for (ic::ClassifierKind kind : ic::kAllClassifierKinds) {
        const ic::ClassifierInfo& info = ic::Describe(kind);
        INFO(ic::ClassifierKindName(kind));
        // A missing entry falls back to the first one, which would explain k-NN under
        // another classifier's name.
        CHECK(info.kind == kind);
        CHECK(Filled(info.idea));
        CHECK(Filled(info.training));
        CHECK(Filled(info.strengths));
        CHECK(Filled(info.weaknesses));
        CHECK(!info.parameters.empty());
        for (const ic::ParameterInfo& parameter : info.parameters) {
            INFO(parameter.id);
            CHECK(Filled(parameter.meaning));
            CHECK(Filled(parameter.effect));
        }
    }
    for (ic::FeatureKind kind : ic::kAllFeatureKinds) {
        const ic::FeatureInfo& info = ic::Describe(kind);
        CHECK(info.kind == kind);
        CHECK(Filled(info.idea));
        CHECK(Filled(info.when));
    }
}

TEST_CASE("Parameter ids are unique and can be looked up") {
    std::set<std::string> ids;
    for (ic::ClassifierKind kind : ic::kAllClassifierKinds) {
        for (const ic::ParameterInfo& parameter : ic::Describe(kind).parameters) {
            CHECK(ids.insert(parameter.id).second);
            CHECK(ic::FindParameter(parameter.id) == &parameter);
        }
    }
    for (const ic::ParameterInfo& parameter : ic::RunParameters()) {
        CHECK(ids.insert(parameter.id).second);
        CHECK(ic::FindParameter(parameter.id) == &parameter);
    }
    CHECK(ic::FindParameter("no.such") == nullptr);
}

TEST_CASE("Every parameter that can be swept is explained in the reference") {
    // The sweep panel puts the reference tooltip next to its selector, so an axis
    // without an entry would be a control with no explanation.
    for (ic::ClassifierKind kind : ic::kAllClassifierKinds) {
        for (const ic::SweepAxis& axis : ic::SweepAxes(kind)) {
            INFO(axis.id);
            CHECK(ic::FindParameter(axis.id) != nullptr);
        }
    }
}

TEST_CASE("The text handed to the assistant names the classifier, its parameters and features") {
    const std::string text = ic::ReferenceText(ic::ClassifierKind::kKnn, ic::FeatureKind::kHog,
                                               ic::Language::kEnglish);
    CHECK(text.find("k-NN") != std::string::npos);
    CHECK(text.find("Neighbours (k)") != std::string::npos);
    CHECK(text.find("HOG") != std::string::npos);
    CHECK(text.find("Epochs") == std::string::npos);
}
