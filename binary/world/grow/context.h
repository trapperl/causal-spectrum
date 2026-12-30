#pragma once
#include "law.h"
#include <deque>
#include <unordered_map>
#include <limits>

namespace world::grow {
using u64=uint64_t;
using u32=uint32_t;
using u16=uint16_t;
using u8=uint8_t;
constexpr u64 MiB=1ull<<20;
constexpr unsigned lanes=7, contexts=lanes*257, history=65536;
constexpr u16 missing=65535;
inline void ensure(bool ok,const char *msg="invalid grow state") {
    if(!ok) throw std::runtime_error(msg);
}
inline void bump(u64& n) { ensure(n!=UINT64_MAX,"counter exhausted"); ++n; }
inline unsigned channel(unsigned lane) {
    return lane<2?lane:lane<5?2:3;
}
inline unsigned address(char c) {
    switch(c) {
        case 'R':return 0; case 'T':return 1; case 'I':return 2; case 'S':return 3;
        default:throw std::invalid_argument("expected R, T, I or S");
    }
}
// Physical addresses are public. Packet length and source identity are absent.
struct History {
    struct Ring {
        std::array<u8,history> data{};
        u64 seen=0;
        u16 lag(unsigned k) const {
            return !k || k>history || k>seen ? missing : data[(seen-k)&(history-1)];
        }
    };
    std::array<Ring,4> rings{};
    unsigned lane(unsigned c) const {
        auto n=rings[c].seen;
        return c<2?c:c==2?2+unsigned(n%3):5+unsigned(n%2);
    }
    void accept(unsigned c,u8 b) {
        auto& r=rings.at(c);
        r.data[r.seen&(history-1)]=b; bump(r.seen);
    }
    void clear(){for(auto& r:rings) r.seen=0;}
    void save(std::ostream& out) const {
        for(auto& r:rings) {
            write(out,r.seen);
            out.write(reinterpret_cast<const char*>(r.data.data()),std::min<u64>(r.seen,history));
        }
        ensure(bool(out));
    }
    void load(std::istream& in) {
        for(auto& r:rings) {
            r.seen=read<u64>(in);
            in.read(reinterpret_cast<char*>(r.data.data()),std::min<u64>(r.seen,history));
        }
        ensure(bool(in));
    }
};

// Globally pooled root, then address and learned suffix continuations.
// Unknown suffixes fall back. Lookup never changes the table.
struct Paths {
    static constexpr unsigned limit=9;
    static constexpr u64 budget=4096*MiB;
    struct Node { u64 key; Row row; };
    struct Path {
        const Row* at[limit]{};
        unsigned used=0;
        u64 pending=0;
    };
    Row global;
    std::array<Row,lanes> roots;
    std::deque<Node> nodes;
    std::unordered_map<u64,u32> index;
    // Includes conservative allowance for buckets, allocator and rehash.
    u64 charged=MiB, refused=0;
    Path find(unsigned lane,const History& h) const {
        Path p;
        auto& r=h.rings[channel(lane)];
        u64 parent=lane+1;
        for(unsigned k=1;k<=limit;++k) {
            auto b=r.lag(k);
            if(b==missing) break;
            auto key=(parent<<8)|b;
            auto it=index.find(key);
            if(it==index.end()) {
                if(k==1 || p.at[p.used-1]->total()>=4) p.pending=key;
                break;
            }
            parent=it->second+lanes+1;
            p.at[p.used++]=&nodes[it->second].row;
        }
        return p;
    }
    Law law(unsigned lane,const Path& p,const Row* a,const Row* b) const {
        Law l;
        l.push(global); l.push(roots[lane]);
        for(unsigned j=0;j<p.used;++j) l.push(*p.at[j]);
        if(a) l.push(*a);
        if(b) l.push(*b);
        return l;
    }
    void add(const Path& p,unsigned lane,u8 b) {
        global.add(b); roots[lane].add(b);
        for(unsigned j=0;j<p.used;++j) {
            // Path pointers refer only to rows in this non-const Paths object.
            auto& r=const_cast<Row&>(*p.at[j]);
            if(charged+2048>budget&&!r.count(b)) {bump(refused); continue;}
            auto old=r.bytes(); r.add(b); charged+=r.bytes()-old;
        }
        if(!p.pending) return;
        if(charged+256>budget) {bump(refused); return;}
        nodes.push_back({p.pending,{}});
        auto& n=nodes.back(); n.row.add(b);
        ensure(index.emplace(n.key,u32(nodes.size()-1)).second);
        charged+=192+n.row.bytes();
    }
    void save(std::ostream& out) const {
        global.save(out);
        for(auto& r:roots) r.save(out);
        write(out,refused); count(out,nodes.size());
        for(auto& n:nodes){write(out,n.key); n.row.save(out);}
    }
    void load(std::istream& in) {
        global=Row::load(in);
        for(auto& r:roots) r=Row::load(in);
        refused=read<u64>(in);
        auto n=sizeOf(in,budget/192);
        for(u32 i=0;i<n;++i) {
            auto key=read<u64>(in);
            ensure((key>>8)>0&&(key>>8)<=lanes+i&&index.emplace(key,i).second);
            nodes.push_back({key,Row::load(in)});
            charged+=192+nodes.back().row.bytes();
            ensure(charged<=budget&&nodes.back().row.total());
        }
    }
};
} // namespace world::grow
