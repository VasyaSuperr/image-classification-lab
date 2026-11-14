// Recursive-descent JSON parser.
#include "ic/json.h"

#include <cstdio>
#include <cstdlib>

namespace ic {
namespace {
class Parser {
public:
    explicit Parser(const std::string& text) : text_(text) {}

    bool Parse(Json& out, std::string* error) {
        SkipSpace();
        const bool ok = Value(out, 0) && (SkipSpace(), at_ == text_.size());
        if (!ok && error != nullptr) {
            *error = "malformed JSON near byte " + std::to_string(at_);
        }
        return ok;
    }

private:
    static constexpr int kMaxDepth = 64;

    void SkipSpace() {
        while (at_ < text_.size() &&
               (text_[at_] == ' ' || text_[at_] == '\t' || text_[at_] == '\n' ||
                text_[at_] == '\r')) {
            ++at_;
        }
    }

    bool Literal(const char* word) {
        const std::string expected(word);
        if (text_.compare(at_, expected.size(), expected) != 0) {
            return false;
        }
        at_ += expected.size();
        return true;
    }

    bool Value(Json& out, int depth) {
        if (depth > kMaxDepth || at_ >= text_.size()) {
            return false;
        }
        const char c = text_[at_];
        if (c == '{') {
            return Object(out, depth);
        }
        if (c == '[') {
            return Array(out, depth);
        }
        if (c == '"') {
            out.type = Json::Type::kString;
            return String(out.string);
        }
        if (c == 't' || c == 'f') {
            out.type = Json::Type::kBool;
            out.boolean = c == 't';
            return Literal(c == 't' ? "true" : "false");
        }
        if (c == 'n') {
            out.type = Json::Type::kNull;
            return Literal("null");
        }
        return Number(out);
    }

    bool Number(Json& out) {
        const char* start = text_.c_str() + at_;
        char* end = nullptr;
        out.number = std::strtod(start, &end);
        if (end == start) {
            return false;
        }
        out.type = Json::Type::kNumber;
        at_ += static_cast<std::size_t>(end - start);
        return true;
    }

    static void AppendUtf8(std::string& out, unsigned code) {
        if (code < 0x80) {
            out += static_cast<char>(code);
        } else if (code < 0x800) {
            out += static_cast<char>(0xC0 | (code >> 6));
            out += static_cast<char>(0x80 | (code & 0x3F));
        } else if (code < 0x10000) {
            out += static_cast<char>(0xE0 | (code >> 12));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (code >> 18));
            out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        }
    }

    bool Hex4(unsigned& code) {
        if (at_ + 4 > text_.size()) {
            return false;
        }
        code = 0;
        for (int i = 0; i < 4; ++i) {
            const char h = text_[at_++];
            code <<= 4;
            if (h >= '0' && h <= '9') {
                code |= static_cast<unsigned>(h - '0');
            } else if (h >= 'a' && h <= 'f') {
                code |= static_cast<unsigned>(h - 'a' + 10);
            } else if (h >= 'A' && h <= 'F') {
                code |= static_cast<unsigned>(h - 'A' + 10);
            } else {
                return false;
            }
        }
        return true;
    }

    bool String(std::string& out) {
        ++at_;
        out.clear();
        while (at_ < text_.size()) {
            const char c = text_[at_++];
            if (c == '"') {
                return true;
            }
            if (c != '\\') {
                out += c;
                continue;
            }
            if (at_ >= text_.size()) {
                return false;
            }
            const char e = text_[at_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned code = 0;
                    if (!Hex4(code)) {
                        return false;
                    }
                    if (code >= 0xD800 && code <= 0xDBFF && at_ + 6 <= text_.size() &&
                        text_[at_] == '\\' && text_[at_ + 1] == 'u') {
                        at_ += 2;
                        unsigned low = 0;
                        if (!Hex4(low)) {
                            return false;
                        }
                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    }
                    AppendUtf8(out, code);
                    break;
                }
                default:
                    return false;
            }
        }
        return false;
    }

    bool Array(Json& out, int depth) {
        out.type = Json::Type::kArray;
        ++at_;
        SkipSpace();
        if (at_ < text_.size() && text_[at_] == ']') {
            ++at_;
            return true;
        }
        while (true) {
            Json item;
            SkipSpace();
            if (!Value(item, depth + 1)) {
                return false;
            }
            out.array.push_back(std::move(item));
            SkipSpace();
            if (at_ >= text_.size()) {
                return false;
            }
            if (text_[at_] == ']') {
                ++at_;
                return true;
            }
            if (text_[at_++] != ',') {
                return false;
            }
        }
    }

    bool Object(Json& out, int depth) {
        out.type = Json::Type::kObject;
        ++at_;
        SkipSpace();
        if (at_ < text_.size() && text_[at_] == '}') {
            ++at_;
            return true;
        }
        while (true) {
            SkipSpace();
            std::string key;
            if (at_ >= text_.size() || text_[at_] != '"' || !String(key)) {
                return false;
            }
            SkipSpace();
            if (at_ >= text_.size() || text_[at_++] != ':') {
                return false;
            }
            SkipSpace();
            Json value;
            if (!Value(value, depth + 1)) {
                return false;
            }
            out.object.emplace_back(std::move(key), std::move(value));
            SkipSpace();
            if (at_ >= text_.size()) {
                return false;
            }
            if (text_[at_] == '}') {
                ++at_;
                return true;
            }
            if (text_[at_++] != ',') {
                return false;
            }
        }
    }

    const std::string& text_;
    std::size_t at_ = 0;
};

}

const Json& Json::operator[](const std::string& key) const {
    static const Json kNull;
    if (type != Type::kObject) {
        return kNull;
    }
    for (const auto& [name, value] : object) {
        if (name == key) {
            return value;
        }
    }
    return kNull;
}

bool ParseJson(const std::string& text, Json& out, std::string* error) {
    out = Json{};
    return Parser(text).Parse(out, error);
}

std::string JsonQuote(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 2);
    out += '"';
    for (const char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char code[8];
                    std::snprintf(code, sizeof(code), "\\u%04x", static_cast<unsigned>(c));
                    out += code;
                } else {
                    out += c;
                }
        }
    }
    out += '"';
    return out;
}

}
