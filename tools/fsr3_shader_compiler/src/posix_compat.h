#pragma once

#include <cstdio>
#include <cwchar>
#include <string>

// Minimal MS CRT compatibility needed by the upstream GLSL driver.
inline int _wfopen_s(FILE** file, const wchar_t* path, const wchar_t* mode)
{
    if (!file || !path || !mode) {
        return 1;
    }
    const std::string narrowPath(path, path + std::wcslen(path));
    const std::string narrowMode(mode, mode + std::wcslen(mode));
    *file = std::fopen(narrowPath.c_str(), narrowMode.c_str());
    return *file ? 0 : 1;
}
