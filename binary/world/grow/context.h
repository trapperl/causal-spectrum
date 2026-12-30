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
template<u64 Capacity> struct SuffixTable {
    static constexpr unsigned limit=9;
    static constexpr u64 budget=Capacity;
    static_assert(budget>=MiB+65536 && budget<=4096*MiB);
    static constexpr u64 reserve=std::min<u64>(16*MiB,(budget-MiB)/16);
    static constexpr u64 live=192,vacant=96;
    static constexpr u32 none=UINT32_MAX;
    // With key == 0 a slot is vacant and links is the next free slot.
    // Otherwise links counts children and protects non-leaves.
    struct Node { u64 key=0; Row row; u32 links=0; };
    struct Path {
        const Row* at[limit]{};
        unsigned used=0;
        u64 pending=0;
        u32 last=none;
    };
    Row global;
    std::array<Row,lanes> roots;
    std::deque<Node> nodes;
    std::unordered_map<u64,u32> index;
    // Charge even empty slots for retained storage and hash buckets. The
    // old refusal counter conflated two events and cannot be split later.
    u64 charged=MiB,legacyRefused=0,refused=0,deniedUpdates=0,evicted=0;
    u32 spare=none,clock=0;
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
            p.last=it->second;
            parent=p.last+lanes+1;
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
    // A leaf has no descendants whose keys could change meaning when its
    // slot is reused. Only the last row of the active path can be a leaf.
    // Rotate over slots and reclaim the least-supported of four candidates.
    // New suffixes may give up after 64 slots. Existing rows take priority.
    bool reclaim(u32 keep,bool required) {
        u32 pick=none,seen=0;
        auto span=required?nodes.size():std::min<size_t>(64,nodes.size());
        for(size_t k=0;k<span;++k) {
            u32 id=clock;
            if(++clock==nodes.size()) clock=0;
            auto& n=nodes[id];
            if(!n.key || n.links || id==keep) continue;
            if(pick==none || n.row.total()<nodes[pick].row.total()) pick=id;
            if(++seen==4 || nodes[pick].row.total()==1) break;
        }
        if(pick==none) return false;
        auto& n=nodes[pick];
        auto parent=n.key>>8;
        if(parent>lanes) {
            auto& count=nodes[parent-lanes-1].links;
            ensure(count>0);
            --count;
        }
        ensure(index.erase(n.key)==1);
        charged-=live+n.row.bytes()-vacant;
        n.row=Row{};n.key=0;n.links=spare;
        spare=pick;
        bump(evicted);
        return true;
    }
    void add(const Path& p,unsigned lane,u8 b) {
        global.add(b); roots[lane].add(b);
        for(unsigned j=0;j<p.used;++j) {
            // Path pointers refer only to rows in this non-const Paths object.
            auto& r=const_cast<Row&>(*p.at[j]);
            // Allow the full 256-cell allocation before mutating this row.
            // Even a saturated revision-1 file can reclaim space immediately.
            // Never skip just the surprising outcomes of a retained row.
            if(charged+2048>budget && !r.count(b)) {
                while(charged+2048>budget) if(!reclaim(p.last,true)) {
                    // A valid table with only the protected chain remaining
                    // fits easily, even with all other slots charged vacant.
                    bump(deniedUpdates);
                    throw std::runtime_error("cannot preserve suffix update");
                }
            }
            auto old=r.bytes(); r.add(b); charged+=r.bytes()-old;
        }
        if(!p.pending) return;
        auto room=[&](){return charged+live+8-(spare==none?0:vacant)<=budget-reserve;};
        if(!room()) {
            reclaim(p.last,false);
            if(!room()) {bump(refused);return;}
        }
        u32 id=spare;
        if(id==none) {
            id=u32(nodes.size());
            nodes.emplace_back();
        } else {
            spare=nodes[id].links;
            charged-=vacant;
        }
        auto& n=nodes[id];
        n.key=p.pending;n.links=0;n.row.add(b);
        ensure(index.emplace(n.key,id).second);
        if(p.last!=none) ++nodes[p.last].links;
        charged+=live+n.row.bytes();
    }
    void save(std::ostream& out) const {
        global.save(out);
        for(auto& r:roots) r.save(out);
        write(out,legacyRefused);write(out,refused);
        write(out,deniedUpdates);write(out,evicted);
        write(out,spare);write(out,clock);
        count(out,nodes.size());
        for(auto& n:nodes) {
            write(out,n.key);
            if(n.key) n.row.save(out);
            else write(out,n.links);
        }
    }
    void load(std::istream& in,unsigned revision=2) {
        ensure(nodes.empty() && (revision==1 || revision==2));
        global=Row::load(in);
        for(auto& r:roots) r=Row::load(in);
        legacyRefused=read<u64>(in);
        if(revision==2) {
            refused=read<u64>(in);deniedUpdates=read<u64>(in);evicted=read<u64>(in);
            spare=read<u32>(in);clock=read<u32>(in);
        }
        auto n=sizeOf(in,(budget-MiB)/(live+8));
        ensure(clock==0 || clock<n);
        for(u32 i=0;i<n;++i) {
            auto key=read<u64>(in);
            if(!key && revision==2) {
                nodes.push_back({0,{},read<u32>(in)});
                charged+=vacant;
                ensure(charged<=budget);
                continue;
            }
            ensure((key>>8)>0 && (key>>8)<=lanes+(revision==1?i:n) &&
                   index.emplace(key,i).second);
            nodes.push_back({key,Row::load(in)});
            charged+=live+nodes.back().row.bytes();
            ensure(charged<=budget&&nodes.back().row.total());
        }
        // Recycled parents need not precede children. Check every chain for
        // holes, cycles and excess depth before accepting the dependency map.
        for(auto& cell:nodes) if(cell.key) {
            auto parent=cell.key>>8;
            if(parent>lanes) ++nodes[parent-lanes-1].links;
            for(unsigned depth=1;parent>lanes;++depth) {
                auto key=nodes[parent-lanes-1].key;
                ensure(key && depth<limit);
                parent=key>>8;
            }
        }
        auto holes=n-index.size();
        for(u32 i=spare;i!=none;i=nodes[i].links) {
            ensure(i<n && !nodes[i].key && holes);
            --holes;
        }
        ensure(holes==0);
    }
};
using Paths=SuffixTable<4096*MiB>;
} // namespace world::grow
