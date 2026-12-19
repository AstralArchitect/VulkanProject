#include <string>
#include <vector>
#include <cstring>
int ffx_sc_wmain(int argc, wchar_t** argv);
int main(int argc, char** argv) {
    std::vector<std::wstring> args;
    args.reserve(argc);
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i], argv[i] + strlen(argv[i]));
    std::vector<wchar_t*> ptrs;
    ptrs.reserve(argc);
    for (auto& arg : args) ptrs.push_back(arg.data());
    return ffx_sc_wmain(argc, ptrs.data());
}
