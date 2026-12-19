#pragma once
#include "pch.hpp"
std::string WCharToUTF8(const std::wstring& wstr);
std::wstring UTF8ToWChar(const std::string& str);
