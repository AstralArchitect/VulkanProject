#pragma once

#include <bit>

// The AMD 1.1.4 host headers assume a 16-bit wchar_t when sizing their
// opaque context.  Linux uses 32-bit wchar_t, so keep the native ABI and
// reserve enough storage for the private context instead of using
// -fshort-wchar (which would break the engine's C++ ABI).
#include <FidelityFX/host/ffx_util.h>
#undef FFX_SDK_DEFAULT_CONTEXT_SIZE
#define FFX_SDK_DEFAULT_CONTEXT_SIZE (1024 * 256)

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <codecvt>
#include <locale>
#include <math.h>
#include <string>

#ifndef _countof
#define _countof(a) (sizeof(a) / sizeof((a)[0]))
#endif

#if !defined(_WIN32)
inline int sprintf_s(char* buffer, size_t size, const char* format, ...)
{
    va_list args;
    va_start(args, format);
    const int result = vsnprintf(buffer, size, format, args);
    va_end(args);
    return result;
}

inline int swprintf_s(wchar_t* buffer, size_t size, const wchar_t* format, ...)
{
    va_list args;
    va_start(args, format);
    const int result = vswprintf(buffer, size, format, args);
    va_end(args);
    return result;
}

inline int strcpy_s(char* destination, size_t size, const char* source)
{
    if (!destination || !source || size == 0) return 1;
    const size_t length = strlen(source);
    if (length >= size) {
        destination[0] = 0;
        return 1;
    }
    memcpy(destination, source, length + 1);
    return 0;
}

inline int wcscpy_s(wchar_t* destination, size_t size, const wchar_t* source)
{
    if (!destination || !source || size == 0) return 1;
    const size_t length = wcslen(source);
    if (length >= size) {
        destination[0] = 0;
        return 1;
    }
    memcpy(destination, source, (length + 1) * sizeof(wchar_t));
    return 0;
}

inline int strcat_s(char* destination, size_t size, const char* source)
{
    if (!destination || !source || size == 0) return 1;
    const size_t a = strlen(destination);
    const size_t b = strlen(source);
    if (a + b >= size) return 1;
    memcpy(destination + a, source, b + 1);
    return 0;
}

inline int wcscat_s(wchar_t* destination, size_t size, const wchar_t* source)
{
    if (!destination || !source || size == 0) return 1;
    const size_t a = wcslen(destination);
    const size_t b = wcslen(source);
    if (a + b >= size) return 1;
    memcpy(destination + a, source, (b + 1) * sizeof(wchar_t));
    return 0;
}

inline int wcstombs_s(size_t* converted, char* destination, size_t destinationSize,
                      const wchar_t* source, size_t count)
{
    if (!destination || !source || destinationSize == 0) return 1;
    std::wstring_convert<std::codecvt_utf8<wchar_t>, wchar_t> converter;
    const std::string value = converter.to_bytes(source);
    const size_t length = std::min(value.size(), count);
    if (length >= destinationSize) {
        destination[0] = 0;
        return 1;
    }
    memcpy(destination, value.data(), length);
    destination[length] = 0;
    if (converted) *converted = length + 1;
    return 0;
}

template <size_t N> inline int strcpy_s(char (&destination)[N], const char* source)
{
    return strcpy_s(destination, N, source);
}
template <size_t N> inline int wcscpy_s(wchar_t (&destination)[N], const wchar_t* source)
{
    return wcscpy_s(destination, N, source);
}
template <size_t N> inline int strcat_s(char (&destination)[N], const char* source)
{
    return strcat_s(destination, N, source);
}
template <size_t N> inline int wcscat_s(wchar_t (&destination)[N], const wchar_t* source)
{
    return wcscat_s(destination, N, source);
}
#endif
