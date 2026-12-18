#pragma once
#include "compiler.h"
class HLSLCompiler : public ICompiler {
public:
 enum Backend { DXC, GDK_SCARLETT_X64, GDK_XBOXONE_X64, FXC };
 HLSLCompiler(Backend, const std::string&, const std::string& p, const std::string& n, const std::string& f, const std::string& o, bool d, bool g) : ICompiler(p,n,f,o,d,g) {}
 bool Compile(Permutation&, const std::vector<std::string>&, std::mutex&) override { return false; }
 bool ExtractReflectionData(Permutation&) override { return false; }
 void WriteBinaryHeaderReflectionData(FILE*, const Permutation&, std::mutex&) override {}
 void WritePermutationHeaderReflectionStructMembers(FILE*) override {}
 void WritePermutationHeaderReflectionData(FILE*, const Permutation&) override {}
};
