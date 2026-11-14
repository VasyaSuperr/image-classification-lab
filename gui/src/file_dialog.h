#pragma once

#include <filesystem>
#include <optional>

namespace gui {

std::optional<std::filesystem::path> OpenImageDialog();
std::optional<std::filesystem::path> OpenDirectoryDialog();
std::optional<std::filesystem::path> SaveCsvDialog();
std::optional<std::filesystem::path> OpenCsvDialog();

}  // namespace gui
