#pragma once
#include "context.h"

namespace world::grow {

// Paired costs in Q16 bits on exactly the same pre-update histories.
// A suspended readout still produces its class signal. Other definitions
// may have found a good use for it even if its own next-byte law is poor.
struct Monitor {
    u64 hits=0, with=0, without=0, fallback=0, last=0, recordings=0, windows=0;
    bool suspended=false;
    void observe(u64 source,u32 actual,u32 alternative,u32 previous) {
        ensure(!suspended && source && source>=last);
        if(source!=last) {bump(recordings);last=source;}
        bump(hits);
        ensure(with<=UINT64_MAX-actual && without<=UINT64_MAX-alternative &&
               fallback<=UINT64_MAX-previous);
        with+=actual;without+=alternative;fallback+=previous;
    }
    // Only at a recording boundary. A bad observation cannot change the
    // predictor that was just used, or turn a packet split into a vote.
    void close() {
        if(suspended || recordings<2 || hits<8) return;
        bump(windows);
        // Compare whole-window losses, never the hindsight winner per byte.
        if(with>without || with>fallback) suspended=true;
        else hits=with=without=fallback=last=recordings=0;
    }
    void save(std::ostream& o) const {
        for(auto x:{hits,with,without,fallback,last,recordings,windows}) write(o,x);
        write(o,u8(suspended));
    }
    static Monitor load(std::istream& in,u64 source) {
        Monitor m;
        for(auto p:{&m.hits,&m.with,&m.without,&m.fallback,&m.last,&m.recordings,&m.windows})
            *p=read<u64>(in);
        auto flag=read<u8>(in);
        ensure(flag<=1 && m.last<=source && m.recordings<=m.last && m.recordings<=m.hits);
        ensure((m.hits==0)==(m.recordings==0) && (m.last==0)==(m.recordings==0));
        ensure(m.hits>UINT64_MAX/(24u<<16) ||
               std::max({m.with,m.without,m.fallback})<=m.hits*(24u<<16));
        m.suspended=flag;
        ensure(!flag || (m.windows && m.hits>=8 && m.recordings>=2 &&
                         m.with>std::min(m.without,m.fallback)));
        return m;
    }
};
} // namespace world::grow
