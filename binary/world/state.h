#pragma once
#include "io.h"
#include <array>
#include <algorithm>
#include <vector>
#include <map>
#include <limits>
#include <string>

namespace world {
using Bytes = std::vector<uint8_t>;
constexpr uint32_t UNIT = 1u << 24;
using Dist = std::array<uint32_t,256>;
constexpr uint16_t absent = 256;

// A closed event is named by a recurring suffix and its actual span.
// Age counts the raw bytes in the open interval at this level.
struct EventMark {
    uint32_t id=0;
    uint16_t word=0;
    uint16_t age=0,span=0;
    uint8_t open=0,children=0,last=0;
};
using EventStack=std::array<EventMark,3>;

// Instantaneous memory travels with a speculative branch. The dictionary,
// fitted questions, role graph and parameter counts do not.
struct State {
    uint64_t n = 0;
    uint32_t part = 0, previous = 0;
    EventStack events{}; // serialized in the CSWORLD4 extension
    std::array<uint8_t,256> ring{};
    std::array<uint16_t,256> after{};
    State() { after.fill(absent); }
    uint16_t lag(unsigned k) const {
        return k < ring.size() && k < n ? ring[(n-1-k)&255] : absent;
    }
    void accept(uint8_t b, uint32_t next) {
        if (n==UINT64_MAX) throw std::overflow_error("stream clock exhausted");
        if (n) after[lag(0)] = b;
        ring[n&255] = b;
        ++n;
        previous=part;
        part=next;
    }
    void save(std::ostream& out) const {
        write(out,n); write(out,part); write(out,previous);
        for(auto b:ring) write(out,b);
        for(auto b:after) write(out,b);
    }
    static State load(std::istream& in) {
        State s;
        s.n=read<uint64_t>(in); s.part=read<uint32_t>(in); s.previous=read<uint32_t>(in);
        for(auto& b:s.ring) b=read<uint8_t>(in);
        for(auto& b:s.after) {
            b=read<uint16_t>(in);
            if(b>absent) throw std::runtime_error("invalid retained byte");
        }
        return s;
    }
};

// Deterministic cumulative apportionment. Reserving one unit for each byte
// is only needed on the final law. Every vector sums exactly to UNIT.
template<class F> inline Dist apportion(uint64_t total, F numerator, bool floor=false) {
    Dist p{};
    uint64_t carry=0;
    uint32_t scale=UNIT-(floor?256:0);
    if(!total) throw std::logic_error("empty law");
    for(unsigned i=0; i<256; ++i) {
        uint64_t n=uint64_t(numerator(i));
        __uint128_t v=__uint128_t(n)*scale+carry;
        p[i]=uint32_t(v/total)+uint32_t(floor);
        carry=uint64_t(v%total);
    }
    return p;
}
inline Dist uniform() { Dist p{}; p.fill(UNIT/256); return p; }

// A row is sparse on disk and in RAM. Saturating the total triggers a
// deterministic half-life for that row, without overflowing a counter.
struct Row {
    std::vector<std::pair<uint8_t,uint32_t>> hits;
    uint32_t n=0;
    uint32_t add(uint8_t b) {
        if(n >= (1u<<29)) {
            n=0;
            for(auto& a:hits) { a.second=(a.second+1)/2; n+=a.second; }
        }
        ++n;
        for(auto& x:hits) if(x.first==b) return ++x.second;
        hits.emplace_back(b,1);
        return 1;
    }
    // Drop this condition for the prior. A location-dependent offset
    // translates observed differences back to ordinary raw bytes.
    Dist law(const Dist& prior, unsigned offset=0, unsigned trust=4) const {
        if(!n) return prior;
        Dist h{};
        for(auto [b,k]:hits) h[(b+offset)&255]=k;
        Dist p{};
        uint64_t rem=0, d=uint64_t(n)+trust;
        for(unsigned i=0;i<256;++i) {
            uint64_t v=uint64_t(h[i])*UNIT+uint64_t(prior[i])*trust+rem;
            p[i]=uint32_t(v/d);
            rem=v%d;
        }
        return p;
    }
    void save(std::ostream& out) const {
        write(out,uint16_t(hits.size()));
        for(auto [b,k]:hits) { write(out,b); write(out,k); }
    }
    static Row load(std::istream& in) {
        Row r;
        bool used[256]={};
        auto m=read<uint16_t>(in);
        for(unsigned i=0;i<m;++i) {
            auto b=read<uint8_t>(in); auto k=read<uint32_t>(in);
            if(used[b]||!k||k>(1u<<29)-r.n) throw std::runtime_error("invalid count row");
            used[b]=true;
            r.hits.emplace_back(b,k); r.n+=k;
        }
        return r;
    }
};
using Rows = std::map<uint64_t,Row>;
inline void saveRows(std::ostream& out,const Rows& rows) {
    count(out,rows.size());
    for(auto& item:rows) { write(out,item.first); item.second.save(out); }
}
inline Rows loadRows(std::istream& in) {
    Rows rows;
    size_t n=sizeOf(in,1u<<28);
    while(n--) {
        auto key=read<uint64_t>(in);
        if(!rows.emplace(key,Row::load(in)).second) throw std::runtime_error("duplicate context");
    }
    return rows;
}

// An integer logarithm in 1/65536 bits, by repeated squaring as in V1.
inline uint32_t log2q(uint32_t x) {
    if(!x) throw std::logic_error("log zero");
    unsigned e=31-unsigned(__builtin_clz(x));
    uint64_t m=uint64_t(x)<<(31-e);
    uint32_t r=e<<16;
    for(int b=15;b>=0;--b) {
        m=m*m>>31;
        if(m>>32) { m>>=1; r|=1u<<b; }
    }
    return r;
}
} // namespace world
