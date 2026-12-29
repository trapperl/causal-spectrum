#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace s162 {
using Mask = std::vector<int>; // increasing column IDs, first is low bit
using Metrics = std::map<std::string,long long>;
using Table = std::array<uint8_t,1024>; // 256*mode + scope index, 255 missing
struct Record {
    int mode;
    std::array<std::array<uint64_t,8>,2> pins;
    std::array<std::array<uint8_t,96>,2> lamps;
};
struct Tape { int d,m; std::vector<Record> rows; };
struct Scope {
    Mask pins;
    std::vector<std::array<int,9>> witnesses; // per pin, zero-based row IDs
    Table table; // all missing for partial support
};
struct Witness { int a,b,lamp,mode,outside; }; // class minima, outside in scope coordinates, mask bits zero
struct Stat { Mask mask; int same,diff,unknown; };
struct Part {
    Mask pins;
    std::vector<int> cls; // canonical (minimum) spelling per spelling
    std::vector<uint8_t> relation; // n*n symmetric, 0 different, 1 same (incl diagonal), 2 unknown
    std::vector<Witness> why; // one per separated class pair, a < b
};
struct Result {
    int n;
    std::vector<Scope> scopes;
    std::vector<Stat> stats; // all evaluated masks, including minimal
    std::vector<Part> parts;
    bool conflict=false;
};
struct Truth {
    int view; // 0=A,..,3=D
    std::vector<Mask> blocks; // sorted pins within block, isolated half first
    std::vector<Mask> scopes;
    std::vector<Table> tables; // D base completion
    int missing_lamp=-1, missing_index=-1, alternate=-1;
    int proposals=0;
};
Result learn(const Tape&,int n,bool frequency);
void generate(Tape&,Truth&,int d,int view,std::array<uint64_t,5> seeds);
Metrics controls(const Tape&,const Truth&,uint64_t seed);
Metrics verify(const Tape&,const Truth&,const Result&);
using Bytes = std::vector<uint8_t>;
Bytes compile_decoder(int d,const Result&);
Metrics check_decoder(const Tape&,const Truth&,const Result&,const Bytes&,uint64_t seed);
}
