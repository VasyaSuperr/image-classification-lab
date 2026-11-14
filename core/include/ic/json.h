// A small JSON reader for the assistant's replies.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace ic {
struct Json {
    enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };

    Type type = Type::kNull;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<Json> array;
    std::vector<std::pair<std::string, Json>> object;

    const Json& operator[](const std::string& key) const;
    bool IsString() const { return type == Type::kString; }
    bool IsArray() const { return type == Type::kArray; }
    bool IsObject() const { return type == Type::kObject; }
};

bool ParseJson(const std::string& text, Json& out, std::string* error = nullptr);

std::string JsonQuote(const std::string& text);

}
