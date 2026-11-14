#include "log.h"

#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>

namespace gui {
namespace {

std::string NowHms() {
    const std::time_t now = std::time(nullptr);
    std::tm parts{};
#ifdef _WIN32
    localtime_s(&parts, &now);
#else
    localtime_r(&now, &parts);
#endif

    std::ostringstream out;
    out << std::put_time(&parts, "%H:%M:%S");
    return out.str();
}

}  // namespace

Log& Log::Instance() {
    static Log instance;
    return instance;
}

void Log::Add(LogLevel level, std::string tag, std::string message) {
    std::lock_guard<std::mutex> guard(mutex_);

    LogEntry entry;
    entry.level = level;
    entry.time = NowHms();
    entry.tag = std::move(tag);
    entry.message = std::move(message);
    entries_.push_back(std::move(entry));

    if (level == LogLevel::kWarn) {
        ++warnings_;
    } else if (level == LogLevel::kError) {
        ++errors_;
    }

    // Trimming from the front keeps the newest entries, which is what the panel shows.
    if (entries_.size() > kCapacity) {
        entries_.erase(entries_.begin(), entries_.begin() + (entries_.size() - kCapacity));
    }
}

std::vector<LogEntry> Log::Snapshot() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return entries_;
}

std::size_t Log::WarningCount() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return warnings_;
}

std::size_t Log::ErrorCount() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return errors_;
}

void Log::Clear() {
    std::lock_guard<std::mutex> guard(mutex_);
    entries_.clear();
    warnings_ = 0;
    errors_ = 0;
}

}  // namespace gui
