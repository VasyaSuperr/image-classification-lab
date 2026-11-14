#include "file_dialog.h"

#include <windows.h>

#include <commdlg.h>
#include <shobjidl.h>

namespace gui {
namespace {

// Scoped COM initialisation: the folder picker needs an initialised apartment, and
// the GUI thread is not one by default.
class ComScope {
public:
    ComScope() {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        owns_ = SUCCEEDED(hr);
    }

    ~ComScope() {
        if (owns_) {
            CoUninitialize();
        }
    }

    ComScope(const ComScope&) = delete;
    ComScope& operator=(const ComScope&) = delete;

private:
    bool owns_ = false;
};

// The dialogs are called from the GUI thread, whose window is the active one. Owned by
// it, a dialog stays in front of the app and blocks it, instead of opening behind it
// while the app, waiting for the answer, looks frozen.
HWND Owner() {
    return GetActiveWindow();
}

}  // namespace

std::optional<std::filesystem::path> OpenImageDialog() {
    wchar_t buffer[MAX_PATH] = {};

    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = Owner();
    ofn.lpstrFilter = L"Images\0*.png;*.jpg;*.jpeg;*.bmp;*.tga\0All files\0*.*\0";
    ofn.lpstrFile = buffer;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;

    if (GetOpenFileNameW(&ofn) == FALSE) {
        return std::nullopt;
    }
    return std::filesystem::path(buffer);
}

std::optional<std::filesystem::path> OpenDirectoryDialog() {
    ComScope com;

    IFileOpenDialog* dialog = nullptr;
    if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL,
                                IID_IFileOpenDialog, reinterpret_cast<void**>(&dialog)))) {
        return std::nullopt;
    }

    std::optional<std::filesystem::path> chosen;

    DWORD options = 0;
    if (SUCCEEDED(dialog->GetOptions(&options)) &&
        SUCCEEDED(dialog->SetOptions(options | FOS_PICKFOLDERS)) &&
        SUCCEEDED(dialog->Show(Owner()))) {
        IShellItem* item = nullptr;
        if (SUCCEEDED(dialog->GetResult(&item))) {
            PWSTR path = nullptr;
            if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path))) {
                chosen = std::filesystem::path(path);
                CoTaskMemFree(path);
            }
            item->Release();
        }
    }

    dialog->Release();
    return chosen;
}

std::optional<std::filesystem::path> SaveCsvDialog() {
    wchar_t buffer[MAX_PATH] = L"results.csv";

    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = Owner();
    ofn.lpstrFilter = L"CSV files\0*.csv\0All files\0*.*\0";
    ofn.lpstrDefExt = L"csv";
    ofn.lpstrFile = buffer;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR;

    if (GetSaveFileNameW(&ofn) == FALSE) {
        return std::nullopt;
    }
    return std::filesystem::path(buffer);
}

std::optional<std::filesystem::path> OpenCsvDialog() {
    wchar_t buffer[MAX_PATH] = {};

    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = Owner();
    ofn.lpstrFilter = L"CSV files\0*.csv\0All files\0*.*\0";
    ofn.lpstrFile = buffer;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;

    if (GetOpenFileNameW(&ofn) == FALSE) {
        return std::nullopt;
    }
    return std::filesystem::path(buffer);
}

}  // namespace gui
