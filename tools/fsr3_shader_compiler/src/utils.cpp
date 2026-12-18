#include "utils.h"
std::string WCharToUTF8(const std::wstring& wstr) { return std::string(wstr.begin(), wstr.end()); }
std::wstring UTF8ToWChar(const std::string& str) { return std::wstring(str.begin(), str.end()); }
