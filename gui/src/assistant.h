#pragma once

#include <string>
#include <vector>

namespace gui {

// Where the assistant's language model runs. A local Ollama server is the default:
// free, offline, and the data never leaves the machine. The Claude API is the option
// for a stronger model when a key is available. "Compatible" covers every service that
// speaks the OpenAI chat-completions format, which includes ChatGPT itself and the
// providers with free tiers (Gemini, Groq, OpenRouter): one client, any of them.
enum class AssistantProvider { kOllama, kClaude, kCompatible };

struct AssistantSettings {
    AssistantProvider provider = AssistantProvider::kOllama;
    // The address, not "localhost": Ollama listens on IPv4 only, and localhost is tried
    // as IPv6 first, which cost two seconds per request on the development machine.
    std::string ollama_host = "http://127.0.0.1:11434";
    std::string ollama_model;
    std::string claude_key;  // falls back to the ANTHROPIC_API_KEY environment variable
    std::string claude_model = "claude-opus-5";
    std::string compatible_url;  // base URL ending in /v1 or the provider's equivalent
    std::string compatible_key;
    std::string compatible_model;
    // Low, because the answers are about measured facts: the default of most services
    // (around 0.7) is tuned for varied writing and made the small local model embroider
    // numbers. Not sent to Claude Opus 5, which rejects sampling parameters.
    float temperature = 0.2f;
};

// Base URLs of the OpenAI-compatible services the settings offer as presets.
struct CompatiblePreset {
    const char* name;
    const char* url;
};
extern const CompatiblePreset kCompatiblePresets[4];

struct ChatMessage {
    std::string role;  // "user" or "assistant"
    std::string content;
};

struct AssistantReply {
    std::string text;
    std::string error;
    bool Ok() const { return error.empty(); }
};

// One blocking round trip; call it off the interface thread.
AssistantReply AskAssistant(const AssistantSettings& settings, const std::string& system,
                            const std::vector<ChatMessage>& history);

// Names of the models the local Ollama server has installed, for the picker.
std::vector<std::string> ListOllamaModels(const std::string& host, std::string* error);

}  // namespace gui
