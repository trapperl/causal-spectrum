#pragma once
#include "context.h"
#include <numeric>
#include <set>
#include <tuple>

namespace world::grow {
constexpr unsigned width=16, window=256, arity=3, perContext=16;
constexpr unsigned maxRules=contexts*perContext;
constexpr u64 absentKey=UINT64_MAX;
struct Field {
    u32 index=1; // lag from causal cursor or global definition number
    u8 source=0; // 0..3 raw, 4 prior firing of an accepted map
    u8 op=0;     // whole value, individual bit 1..8, right shift 9..15
    void save(std::ostream& o) const { write(o,index);write(o,source);write(o,op); }
    static Field load(std::istream& in,unsigned bound) {
        Field f{read<u32>(in),read<u8>(in),read<u8>(in)};
        ensure(f.op<=15 && (f.source<4?(f.index&&f.index<=history):f.source==4&&f.index<bound));
        return f;
    }
    bool operator==(const Field& f) const {
        return index==f.index && source==f.source && op==f.op;
    }
};
struct Cell {
    u64 key=0;
    u16 id=0;
    Row raw;
};
// Immutable definition. Preserve the actual spelling counts even when pooled.
struct Rule {
    std::vector<Field> input;
    std::vector<Cell> cells;
    std::vector<Row> pooled;
    unsigned owner=0,depth=1;
    u16 signal=missing;
    bool noisy=false, retired=false;
    int lookup(u64 k) const {
        if(k==absentKey) return -1;
        auto it=std::lower_bound(cells.begin(),cells.end(),k,[](auto& c,u64 v){return c.key<v;});
        return it==cells.end()||it->key!=k?-1:int(it-cells.begin());
    }
    const Row* prediction(int i) const {
        return i<0 ? nullptr : &pooled[cells[size_t(i)].id];
    }
    bool shared(int i) const {
        return i>=0 && prediction(i)->total()>cells[i].raw.total();
    }
    bool contradicts(int i,u8 b) const {
        return !noisy && shared(i) && !cells[i].raw.count(b);
    }
    void rebuild() {
        unsigned n=0;
        for(auto& c:cells) n=std::max(n,unsigned(c.id)+1);
        ensure(n<=cells.size() && n>0);
        pooled.clear(); pooled.resize(n);
        for(auto& c:cells)
            for(unsigned b=0;b<256;++b)
                for(auto m=c.raw.count(b);m;--m) pooled[c.id].add(b);
        for(auto& p:pooled) ensure(p.total()>0);
    }
    void exact() {
        // Only identical deterministic rows can share without the noise gate.
        std::map<unsigned,unsigned> seen;
        unsigned next=0;
        for(auto& c:cells) {
            unsigned b=0;
            while(b<256&&!c.raw.count(b)) ++b;
            if(b<256 && c.raw.count(b)==c.raw.total() && c.raw.total()>=4) {
                auto [it,fresh]=seen.emplace(b,next);
                if(fresh) ++next;
                c.id=u16(it->second);
            } else c.id=u16(next++);
        }
        rebuild();
    }
    u64 charge() const {
        // Bounded by 256 training sites. Include container and index allowances.
        return 512+input.size()*32+cells.size()*256+pooled.size()*128+
               32*std::accumulate(cells.begin(),cells.end(),u64(0),
                 [](u64 n,const Cell& c){return n+c.raw.total();});
    }
    void save(std::ostream& o) const {
        write(o,u32(owner)); write(o,signal);
        write(o,u8(noisy));write(o,u8(retired));
        count(o,input.size());for(auto& f:input) f.save(o);
        count(o,cells.size());
        for(auto& c:cells) {write(o,c.key);write(o,c.id);c.raw.save(o);}
    }
    static Rule load(std::istream& in,const std::deque<Rule>& graph) {
        Rule r;
        r.owner=read<u32>(in);r.signal=read<u16>(in);
        auto flag=[&](){auto b=read<u8>(in);ensure(b<=1);return b!=0;};
        r.noisy=flag();r.retired=flag();
        ensure(r.owner<contexts);
        auto k=sizeOf(in,arity);ensure(k>0);
        while(k--) {
            auto f=Field::load(in,graph.size());
            if(f.source==4) r.depth=std::max(r.depth,1+graph[f.index].depth);
            r.input.push_back(f);
        }
        auto n=sizeOf(in,window);
        unsigned total=0;
        while(n--) {
            Cell c;
            c.key=read<u64>(in);c.id=read<u16>(in);c.raw=Row::load(in);
            ensure((r.cells.empty()||c.key>r.cells.back().key) &&
                   (c.key>>(16*r.input.size()))==0 && c.raw.total()>=2 &&
                   c.raw.total()<=window-total);
            total+=c.raw.total();r.cells.push_back(std::move(c));
        }
        if(r.noisy) r.rebuild();
        else {
            std::vector<u16> original;
            for(auto& c:r.cells) original.push_back(c.id);
            r.exact();
            for(size_t i=0;i<r.cells.size();++i) ensure(original[i]==r.cells[i].id);
        }
        ensure(r.signal==missing||r.signal<r.pooled.size());
        return r;
    }
};

struct Sample {
    std::array<u16,width> x{};
    u8 y=0;
};
struct Batch {
    std::array<Field,width> fields{};
    std::vector<Sample> sites;
    void save(std::ostream& o) const {
        count(o,sites.size());
        if(!sites.empty()) for(auto& f:fields) f.save(o);
        for(auto& p:sites) {for(auto t:p.x) write(o,t);write(o,p.y);}
    }
    void load(std::istream& in,unsigned bound) {
        sites.resize(sizeOf(in,window-1));
        if(!sites.empty()) for(auto& f:fields) f=Field::load(in,bound);
        for(auto& p:sites){for(auto& v:p.x) v=read<u16>(in);p.y=read<u8>(in);}
    }
    // Use an observed opposite response as a counterexample. Shrink while
    // no supporting site with the desired response covers the projection.
    unsigned witness(unsigned i,unsigned j) const {
        if(sites[i].y==sites[j].y) return 0;
        unsigned use=0;
        for(unsigned k=0;k<width;++k) if(sites[i].x[k]!=missing) use|=1u<<k;
        auto covered=[&](unsigned mask) {
            for(auto& s:sites) if(s.y==sites[j].y) {
                unsigned bits=mask;
                while(bits) {
                    unsigned b=__builtin_ctz(bits);
                    if(s.x[b]!=sites[i].x[b]) break;
                    bits&=bits-1;
                }
                if(!bits) return true;
            }
            return false;
        };
        if(covered(use)) return 0;
        for(unsigned b=0;b<width;++b) if(!covered(use&~(1u<<b))) use&=~(1u<<b);
        return use;
    }
    struct Choice {
        unsigned mask=0;
        int64_t gain=0;
        unsigned cost=1;
        void offer(unsigned f,int64_t g,unsigned c) {
            if(g*cost>gain*c){mask=f;gain=g;cost=c;}
        }
    };
    // Screening only. Leave-one-out collision gain over the unconditional
    // byte frequency, computed by sorting joint spellings with their outcomes.
    std::pair<Choice,Choice> search() const {
        Choice best,profile;
        std::array<unsigned,256> marg{};
        for(auto& s:sites) ++marg[s.y];
        std::array<u64,window> data{};
        auto offer=[&](unsigned mask) {
            unsigned n=0;
            for(auto& s:sites) {
                u64 key=project(s,mask);
                if(key!=absentKey) data[n++]=(key<<8)|s.y;
            }
            if(n<window/4) return;
            std::sort(data.begin(),data.begin()+n);
            unsigned m=0,eligible=0;
            int64_t gain=0;
            constexpr int64_t scale=1<<20;
            for(unsigned i=0;i<n;) {
                unsigned j=i+1;
                while(j<n && (data[j]>>8)==(data[i]>>8)) ++j;
                if(j-i>=2) {
                    ++m; eligible+=j-i;
                    for(unsigned a=i;a<j;) {
                        unsigned k=a+1;
                        while(k<j && data[k]==data[a]) ++k;
                        gain+=(k-a)*(scale*(k-a-1)/(j-i-1)-
                                     scale*(marg[data[a]&255]-1)/(window-1));
                        a=k;
                    }
                }
                i=j;
            }
            if(m<2||eligible<window/4) return;
            unsigned cost=8+__builtin_popcount(mask)+m;
            best.offer(mask,gain,cost);
            // Repeated blocks are eligible for a panel even at zero gain.
            if(m>=10) profile.offer(mask,int64_t(eligible)+std::max<int64_t>(0,gain),cost);
        };
        for(unsigned i=0;i<width;++i) {
            offer(1u<<i);
            for(unsigned j=0;j<i;++j) offer((1u<<i)|(1u<<j));
        }
        std::set<unsigned> patterns;
        for(unsigned i=0;i<window;i+=4) {
            auto mask=witness(i,(i+1)%window);
            if(__builtin_popcount(mask)==3) patterns.insert(mask);
        }
        for(auto f:patterns) offer(f);
        return {best,profile};
    }
    static u64 project(const Sample& s,unsigned mask) {
        u64 key=0;
        while(mask) {
            auto v=s.x[__builtin_ctz(mask)];
            if(v==missing) return absentKey;
            key=(key<<16)|v; mask&=mask-1;
        }
        return key;
    }
    Rule fit(unsigned mask,unsigned owner,const std::deque<Rule>& graph,bool roster) const {
        Rule r;r.owner=owner;
        if(!mask) return r;
        for(unsigned i=0;i<width;++i) if(mask&(1u<<i)) {
            auto f=fields[i];
            if(f.source==4) r.depth=std::max(r.depth,graph[f.index].depth+1);
            r.input.push_back(f);
        }
        std::map<u64,Row> rows;
        for(auto& s:sites) {
            u64 k=project(s,mask);
            if(k!=absentKey) rows[k].add(s.y);
        }
        for(auto& kv:rows) if(kv.second.total()>=2)
            r.cells.push_back({kv.first,0,std::move(kv.second)});
        if(roster && r.cells.size()>16) {
            std::stable_sort(r.cells.begin(),r.cells.end(),[](auto& a,auto& b){
                return a.raw.total()>b.raw.total();
            });
            r.cells.resize(16);
            std::sort(r.cells.begin(),r.cells.end(),[](auto& a,auto& b){return a.key<b.key;});
        }
        r.exact();
        return r;
    }
};
} // namespace world::grow
