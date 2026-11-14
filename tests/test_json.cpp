#include "ic/json.h"

#include <catch2/catch_test_macros.hpp>

#include <string>

TEST_CASE("A service response is parsed and fields are picked out") {
    const std::string text = R"({
        "message": {"role": "assistant", "content": "Use HOG + MLP"},
        "done": true,
        "eval_count": 42,
        "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "ok"}]
    })";

    ic::Json json;
    REQUIRE(ic::ParseJson(text, json));
    CHECK(json["message"]["content"].string == "Use HOG + MLP");
    CHECK(json["done"].boolean);
    CHECK(json["eval_count"].number == 42.0);
    REQUIRE(json["content"].IsArray());
    CHECK(json["content"].array[1]["text"].string == "ok");
    CHECK(json["missing"]["deeper"].type == ic::Json::Type::kNull);
}

TEST_CASE("Unicode escapes become UTF-8, including surrogate pairs") {
    ic::Json json;
    // "Привіт" as escapes, then U+1F600 as a surrogate pair.
    REQUIRE(ic::ParseJson(R"("Привіт 😀")", json));
    CHECK(json.string == "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD1\x96\xD1\x82 \xF0\x9F\x98\x80");
}

TEST_CASE("Quoting and parsing round-trip awkward text") {
    const std::string awkward = "line one\nquote \" backslash \\ tab\t \xD0\xBA\xD1\x96\xD1\x82";
    ic::Json json;
    REQUIRE(ic::ParseJson(ic::JsonQuote(awkward), json));
    CHECK(json.string == awkward);
}

TEST_CASE("Malformed input is rejected rather than half-read") {
    ic::Json json;
    std::string error;
    CHECK_FALSE(ic::ParseJson(R"({"a": 1,})", json, &error));
    CHECK_FALSE(error.empty());
    CHECK_FALSE(ic::ParseJson(R"({"a": "unterminated})", json));
    CHECK_FALSE(ic::ParseJson(R"([1, 2] trailing)", json));
    CHECK_FALSE(ic::ParseJson(std::string(200, '['), json));
}
