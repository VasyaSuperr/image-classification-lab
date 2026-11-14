#include "assistant.h"

#include "ic/json.h"

#include <windows.h>

#include <winhttp.h>

#include <cstdlib>
#include <iterator>
#include <memory>

namespace gui {
namespace {

std::wstring Widen(const std::string& text) {
    if (text.empty()) {
        return {};
    }
    const int length = MultiByteToWideChar(CP_UTF8, 0, text.data(),
                                           static_cast<int>(text.size()), nullptr, 0);
    std::wstring wide(static_cast<std::size_t>(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), wide.data(),
                        length);
    return wide;
}

struct HandleCloser {
    void operator()(void* handle) const {
        if (handle != nullptr) {
            WinHttpCloseHandle(handle);
        }
    }
};
using Handle = std::unique_ptr<void, HandleCloser>;

struct HttpResponse {
    int status = 0;
    std::string body;
    std::string error;
};

// WinHTTP ships with Windows, so the assistant adds no dependency to the build.
HttpResponse Http(const char* method, const std::string& url,
                  const std::vector<std::string>& headers, const std::string& body) {
    HttpResponse response;
    const std::wstring wide_url = Widen(url);

    URL_COMPONENTS parts = {};
    parts.dwStructSize = sizeof(parts);
    wchar_t host[256] = {};
    wchar_t path[2048] = {};
    parts.lpszHostName = host;
    parts.dwHostNameLength = static_cast<DWORD>(std::size(host));
    parts.lpszUrlPath = path;
    parts.dwUrlPathLength = static_cast<DWORD>(std::size(path));
    if (!WinHttpCrackUrl(wide_url.c_str(), 0, 0, &parts)) {
        response.error = "not a valid address: " + url;
        return response;
    }

    Handle session(WinHttpOpen(L"ImageClassificationLab/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                               WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
    if (!session) {
        response.error = "could not start an HTTP session";
        return response;
    }
    // A local model on a laptop GPU can take well over a minute for a long answer,
    // so the receive timeout is generous; connecting should never take that long.
    WinHttpSetTimeouts(session.get(), 5000, 10000, 30000, 300000);

    Handle connection(WinHttpConnect(session.get(), host, parts.nPort, 0));
    if (!connection) {
        response.error = "could not reach " + url;
        return response;
    }

    const bool secure = parts.nScheme == INTERNET_SCHEME_HTTPS;
    Handle request(WinHttpOpenRequest(connection.get(), Widen(method).c_str(), path, nullptr,
                                      WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                                      secure ? WINHTTP_FLAG_SECURE : 0));
    if (!request) {
        response.error = "could not open the request";
        return response;
    }

    std::wstring header_block;
    for (const std::string& header : headers) {
        header_block += Widen(header) + L"\r\n";
    }

    const BOOL sent = WinHttpSendRequest(
        request.get(), header_block.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : header_block.c_str(),
        static_cast<DWORD>(-1L), body.empty() ? WINHTTP_NO_REQUEST_DATA : const_cast<char*>(body.data()),
        static_cast<DWORD>(body.size()), static_cast<DWORD>(body.size()), 0);
    if (!sent || !WinHttpReceiveResponse(request.get(), nullptr)) {
        response.error = "no answer from " + url + " (error " + std::to_string(GetLastError()) + ")";
        return response;
    }

    DWORD status = 0;
    DWORD status_size = sizeof(status);
    WinHttpQueryHeaders(request.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_size, WINHTTP_NO_HEADER_INDEX);
    response.status = static_cast<int>(status);

    DWORD available = 0;
    while (WinHttpQueryDataAvailable(request.get(), &available) && available > 0) {
        std::string chunk(available, '\0');
        DWORD read = 0;
        if (!WinHttpReadData(request.get(), chunk.data(), available, &read)) {
            break;
        }
        response.body.append(chunk.data(), read);
    }
    return response;
}

// The service's own error text when it sent one, the status code otherwise.
std::string ServiceError(const HttpResponse& response, const ic::Json& json) {
    const ic::Json& error = json["error"];
    if (error.IsString()) {
        return error.string;
    }
    if (error["message"].IsString()) {
        return error["message"].string;
    }
    return "HTTP " + std::to_string(response.status);
}

AssistantReply AskOllama(const AssistantSettings& settings, const std::string& system,
                         const std::vector<ChatMessage>& history) {
    AssistantReply reply;
    std::string model = settings.ollama_model;
    if (model.empty()) {
        // No model was chosen because the list never arrived. Ask again, so the message
        // says what is actually wrong rather than asking for a choice there is none of.
        std::string error;
        const std::vector<std::string> models = ListOllamaModels(settings.ollama_host, &error);
        if (!error.empty()) {
            reply.error = "Ollama does not answer at " + settings.ollama_host +
                          ". Start Ollama (or run \"ollama serve\"), or choose another service under Model.";
            return reply;
        }
        if (models.empty()) {
            reply.error = "Ollama has no models. Download one, for example \"ollama pull qwen2.5:7b\".";
            return reply;
        }
        model = models.front();
    }

    // Ollama runs a model with 4096 tokens of room unless told otherwise, and drops the
    // start of a longer request without a word: the instructions go first. One question
    // with its context already takes about 3100, so a few turns of history would push the
    // rules out mid-conversation.
    std::string body = "{\"model\":" + ic::JsonQuote(model) +
                       ",\"stream\":false,\"options\":{\"num_ctx\":8192,\"temperature\":" +
                       std::to_string(settings.temperature) +
                       "},\"messages\":[{\"role\":\"system\",\"content\":" +
                       ic::JsonQuote(system) + "}";
    for (const ChatMessage& message : history) {
        body += ",{\"role\":" + ic::JsonQuote(message.role) +
                ",\"content\":" + ic::JsonQuote(message.content) + "}";
    }
    body += "]}";

    const HttpResponse response = Http("POST", settings.ollama_host + "/api/chat",
                                       {"Content-Type: application/json"}, body);
    if (!response.error.empty()) {
        reply.error = response.error + ". Is Ollama running?";
        return reply;
    }

    ic::Json json;
    if (!ic::ParseJson(response.body, json)) {
        reply.error = "unreadable answer from Ollama";
        return reply;
    }
    if (response.status != 200) {
        reply.error = ServiceError(response, json);
        return reply;
    }
    reply.text = json["message"]["content"].string;
    if (reply.text.empty()) {
        reply.error = "Ollama returned an empty answer";
    }
    return reply;
}

AssistantReply AskClaude(const AssistantSettings& settings, const std::string& system,
                         const std::vector<ChatMessage>& history) {
    AssistantReply reply;
    std::string key = settings.claude_key;
    if (key.empty()) {
        char* from_environment = nullptr;
        std::size_t length = 0;
        if (_dupenv_s(&from_environment, &length, "ANTHROPIC_API_KEY") == 0 &&
            from_environment != nullptr) {
            key = from_environment;
        }
        std::free(from_environment);
    }
    if (key.empty()) {
        reply.error = "no Claude API key: enter one or set ANTHROPIC_API_KEY";
        return reply;
    }

    // "fallbacks": "default" lets the service retry a request its safety classifiers
    // decline on the model it recommends for that case, instead of returning nothing.
    std::string body = "{\"model\":" + ic::JsonQuote(settings.claude_model) +
                       ",\"max_tokens\":4096,\"fallbacks\":\"default\",\"system\":" +
                       ic::JsonQuote(system) + ",\"messages\":[";
    for (std::size_t i = 0; i < history.size(); ++i) {
        body += (i == 0 ? "" : ",");
        body += "{\"role\":" + ic::JsonQuote(history[i].role) +
                ",\"content\":" + ic::JsonQuote(history[i].content) + "}";
    }
    body += "]}";

    const HttpResponse response =
        Http("POST", "https://api.anthropic.com/v1/messages",
             {"Content-Type: application/json", "x-api-key: " + key,
              "anthropic-version: 2023-06-01", "anthropic-beta: server-side-fallback-2026-07-01"},
             body);
    if (!response.error.empty()) {
        reply.error = response.error;
        return reply;
    }

    ic::Json json;
    if (!ic::ParseJson(response.body, json)) {
        reply.error = "unreadable answer from the Claude API";
        return reply;
    }
    if (response.status != 200) {
        reply.error = ServiceError(response, json);
        return reply;
    }
    if (json["stop_reason"].string == "refusal") {
        reply.error = "the model declined to answer this question";
        return reply;
    }

    // The answer may open with thinking blocks; only the text blocks are the reply.
    for (const ic::Json& block : json["content"].array) {
        if (block["type"].string == "text") {
            reply.text += block["text"].string;
        }
    }
    if (reply.text.empty()) {
        reply.error = "the Claude API returned no text";
    }
    return reply;
}

AssistantReply AskCompatible(const AssistantSettings& settings, const std::string& system,
                             const std::vector<ChatMessage>& history) {
    AssistantReply reply;
    if (settings.compatible_url.empty() || settings.compatible_model.empty()) {
        reply.error = "enter the service address and a model name";
        return reply;
    }

    std::string body = "{\"model\":" + ic::JsonQuote(settings.compatible_model) +
                       ",\"temperature\":" + std::to_string(settings.temperature) +
                       ",\"messages\":[{\"role\":\"system\",\"content\":" +
                       ic::JsonQuote(system) + "}";
    for (const ChatMessage& message : history) {
        body += ",{\"role\":" + ic::JsonQuote(message.role) +
                ",\"content\":" + ic::JsonQuote(message.content) + "}";
    }
    body += "]}";

    std::string url = settings.compatible_url;
    while (!url.empty() && url.back() == '/') {
        url.pop_back();
    }
    std::vector<std::string> headers = {"Content-Type: application/json"};
    if (!settings.compatible_key.empty()) {
        headers.push_back("Authorization: Bearer " + settings.compatible_key);
    }

    const HttpResponse response = Http("POST", url + "/chat/completions", headers, body);
    if (!response.error.empty()) {
        reply.error = response.error;
        return reply;
    }

    ic::Json json;
    if (!ic::ParseJson(response.body, json)) {
        reply.error = "unreadable answer from " + url;
        return reply;
    }
    if (response.status != 200) {
        reply.error = ServiceError(response, json);
        return reply;
    }
    const ic::Json& choices = json["choices"];
    if (choices.IsArray() && !choices.array.empty()) {
        reply.text = choices.array.front()["message"]["content"].string;
    }
    if (reply.text.empty()) {
        reply.error = "the service returned no text";
    }
    return reply;
}

}  // namespace

const CompatiblePreset kCompatiblePresets[4] = {
    {"OpenAI (ChatGPT)", "https://api.openai.com/v1"},
    {"Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai"},
    {"Groq", "https://api.groq.com/openai/v1"},
    {"OpenRouter", "https://openrouter.ai/api/v1"},
};

AssistantReply AskAssistant(const AssistantSettings& settings, const std::string& system,
                            const std::vector<ChatMessage>& history) {
    switch (settings.provider) {
        case AssistantProvider::kClaude:
            return AskClaude(settings, system, history);
        case AssistantProvider::kCompatible:
            return AskCompatible(settings, system, history);
        case AssistantProvider::kOllama:
            break;
    }
    return AskOllama(settings, system, history);
}

std::vector<std::string> ListOllamaModels(const std::string& host, std::string* error) {
    std::vector<std::string> names;
    const HttpResponse response = Http("GET", host + "/api/tags", {}, {});
    ic::Json json;
    if (!response.error.empty() || response.status != 200 || !ic::ParseJson(response.body, json)) {
        if (error != nullptr) {
            *error = "Ollama is not answering at " + host;
        }
        return names;
    }
    for (const ic::Json& model : json["models"].array) {
        if (model["name"].IsString()) {
            names.push_back(model["name"].string);
        }
    }
    return names;
}

}  // namespace gui
