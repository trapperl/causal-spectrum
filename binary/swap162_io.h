#pragma once
// Private, same-machine pipe protocol. Fixed-width scalar fields, no struct
// padding. Only the learner's input is a tape. No seeds or view identifiers.
#include "swap162.h"
#include <iostream>
#include <stdexcept>

namespace s162 {
inline constexpr int lengths[]={1024,2048,4096,8192,24576};

template<bool Writing> struct Pipe {
    size_t bytes=0;
    void raw(void* p,size_t n) {
        if (!n) return;
        bytes+=n;
        if constexpr (Writing) std::cout.write(static_cast<char*>(p),n);
        else std::cin.read(static_cast<char*>(p),n);
    }
    void number(int& x) {
        static_assert(sizeof(int)==4);
        raw(&x,4);
    }
    template<class V> void size(V& v,int cap) {
        int n=v.size();
        number(n);
        if (n<0 || n>cap) throw std::runtime_error("packet length");
        if constexpr (!Writing) v.resize(n);
    }
    void blob(Bytes& b) { size(b,16<<20); raw(b.data(),b.size()); }
    void ints(Mask& v,int cap=8) {
        size(v,cap);
        raw(v.data(),4*v.size());
    }
    // Header d,m is followed by exactly n records. A prefix is a byte prefix.
    void tape(Tape& t,int n) {
        number(t.d); number(t.m);
        if (t.d<8 || t.d>512 || t.d%64 || t.m<1 || t.m>96)
            throw std::runtime_error("tape shape");
        if constexpr (!Writing) t.rows.resize(n);
        if (int(t.rows.size())!=n) throw std::runtime_error("tape rows");
        for (auto& f : t.rows) {
            number(f.mode);
            for (int k=0;k<2;++k) {
                raw(f.pins[k].data(),t.d/8);
                raw(f.lamps[k].data(),t.m);
            }
        }
    }
    void packet(Result& r) {
        number(r.n);
        int c=r.conflict;
        number(c); r.conflict=c;
        size(r.scopes,96);
        for (auto& s : r.scopes) {
            ints(s.pins); size(s.witnesses,8);
            for (auto& w : s.witnesses) raw(w.data(),9*4);
            raw(s.table.data(),1024);
        }
        size(r.stats,96*255);
        for (auto& s : r.stats) {
            ints(s.mask);
            number(s.same); number(s.diff); number(s.unknown);
        }
        size(r.parts,96*255);
        for (auto& p : r.parts) {
            ints(p.pins); ints(p.cls,256); blob(p.relation);
            size(p.why,32640);
            for (auto& w : p.why) {
                number(w.a); number(w.b); number(w.lamp); number(w.mode); number(w.outside);
            }
        }
    }
};
inline void streams() {
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    std::cin.exceptions(std::ios::badbit|std::ios::failbit);
    std::cout.exceptions(std::ios::badbit|std::ios::failbit);
}
inline void end_input() {
    if (std::cin.peek()!=EOF) throw std::runtime_error("packet trailing bytes");
}
}
