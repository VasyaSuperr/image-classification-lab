#pragma once

#include <mutex>
#include <string>
#include <vector>

namespace gui {

enum class LogLevel {
    kInfo,
    kOk,
    kWarn,
    kError,
};

struct LogEntry {
    LogLevel level = LogLevel::kInfo;
    std::string time;      // HH:MM:SS
    std::string tag;       // short verb: scan, read, fit, ep 10
    std::string message;
};

// Application-wide log. Worker threads write to it while the interface reads it every
// frame, so every access is behind the mutex and the buffer is capped.
class Log {
public:
    static Log& Instance();

    void Add(LogLevel level, std::string tag, std::string message);

    void Info(std::string tag, std::string message) {
        Add(LogLevel::kInfo, std::move(tag), std::move(message));
    }
    void Ok(std::string tag, std::string message) {
        Add(LogLevel::kOk, std::move(tag), std::move(message));
    }
    void Warn(std::string tag, std::string message) {
        Add(LogLevel::kWarn, std::move(tag), std::move(message));
    }
    void Error(std::string tag, std::string message) {
        Add(LogLevel::kError, std::move(tag), std::move(message));
    }

    std::vector<LogEntry> Snapshot() const;
    std::size_t WarningCount() const;
    std::size_t ErrorCount() const;
    void Clear();

private:
    Log() = default;

    static constexpr std::size_t kCapacity = 400;

    mutable std::mutex mutex_;
    std::vector<LogEntry> entries_;
    std::size_t warnings_ = 0;
    std::size_t errors_ = 0;
};

}  // namespace gui
