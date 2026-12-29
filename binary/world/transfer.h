#pragma once
#include "role_tree.h"
#include <numeric>
#include <sstream>

namespace world {

// A completed spelling is the source. The two bytes after its closure
// are the joint outcome. The second read is conditional on the first.
// Discovery and estimation use disjoint sets of source closures.
class Transfer {
public:
    struct Read {
        std::array<Dist,4> law{}; // literal suffix, shape, random, learned
        uint32_t role=0, support=0, quarters=0;
    };
    struct Comparison {
        uint64_t a=0,b=0,na=0,nb=0;
        uint16_t witness=0;
        bool measured=false, equal=false;
    };
private:
    static void require(bool ok) {
        if(!ok) throw std::runtime_error("invalid transfer evidence");
    }
    using Joint=std::map<uint16_t,uint64_t>;
    using Costs=std::array<uint64_t,5>;
    static constexpr unsigned stride=257;
    // Each row has 256 conditional second-byte keys and one first-byte key.
    using Keys=std::array<uint32_t,6>;
    RoleTree tree;
    std::vector<RoleTree::Example> discovery;
    std::map<uint32_t,Row> rows;
    std::map<uint16_t,Joint> exact;
    std::array<std::array<Costs,3>,8> gate{};
    uint64_t seen=0;

    Keys keys(const Bytes& x,unsigned prefix) const {
        if(x.size()<2 || x.size()>216 || prefix>256)
            throw std::invalid_argument("expected complete event and optional first byte");
        auto last=x.back();
        unsigned tail=(unsigned(x[x.size()-2])<<8)|last;
        Keys k={0,1u+last,257u+tail,66000u+unsigned(x.size())*256+last,
                130000u+tree.randomLeaf(x),131000u+tree.leaf(x)};
        for(auto& i:k) i=i*stride+prefix;
        return k;
    }
    static unsigned weight(const Costs& costs) {
        return unsigned(std::min_element(costs.begin(),costs.end())-costs.begin());
    }
    static unsigned band(const Row& r,unsigned prefix) {
        return (prefix<256?4:0)+(r.n==0?0:r.n<8?1:r.n<64?2:3);
    }
    static unsigned prior(const Row& r) { return 4+2*unsigned(r.hits.size()); }
    // Score only the actual outcome before updating the rows. Here each
    // probability is rounded down independently with a one-unit floor.
    // Inference uses cumulative rounding to conserve total mass.
    static unsigned mass(const Row& r,unsigned back,uint8_t y) {
        uint64_t k=prior(r),v=k*back;
        for(auto [b,n]:r.hits) if(b==y) {v+=uint64_t(n)*UNIT; break;}
        return std::max(1u,unsigned(v/(r.n+k)));
    }
    void record(const Keys& keys,unsigned prefix,uint8_t y) {
        std::array<Row*,6> r;
        for(unsigned i=0;i<6;++i) r[i]=&rows[keys[i]];
        unsigned base=UNIT/256;
        for(unsigned i=0;i<3;++i) base=mass(*r[i],base,y);
        auto& bucket=gate[band(*r[2],prefix)];
        for(unsigned i=0;i<3;++i) {
            unsigned extra=mass(*r[i+3],base,y);
            for(unsigned j=0;j<=4;++j) {
                unsigned v=((4-j)*base+j*extra)/4;
                bucket[i][j]+=(24u<<16)-log2q(v);
            }
        }
        for(auto p:r) p->add(y);
    }
    static uint64_t sum(const Joint& row) {
        uint64_t n=0;
        for(auto p:row) n+=p.second;
        return n;
    }
public:
    uint64_t observations() const { return seen; }
    unsigned leaves() const { return tree.leaves(); }
    std::string path(const Bytes& x) const { return tree.leaves()?tree.path(x):"learning"; }
    unsigned role(const Bytes& x) const { return tree.leaves()?1+tree.leaf(x):0; }

    void add(const Bytes& x,uint16_t word,uint8_t first,uint8_t second) {
        uint16_t pair=uint16_t((unsigned(first)<<8)|second);
        ++seen;
        if(!tree.leaves()) {
            discovery.push_back({x,pair});
            if(discovery.size()==RoleTree::sample) {
                tree.fit(discovery);
                discovery.clear();
                discovery.shrink_to_fit();
            }
            return;
        }
        if(word) ++exact[word][pair];
        auto k=keys(x,256);
        record(k,256,first);
        for(auto& id:k) id-=256u-first;
        record(k,first,second);
    }
    // Before accepting the second byte, the event still fits in the
    // 256-byte live ring. Every event spans >=2 bytes, so no intervening
    // closure at this level can overwrite the source.
    void observe(const State& s,unsigned l,uint8_t second) {
        const auto& m=s.events.at(l);
        if(!m.id || m.age!=1) return;
        add(spelling(s,l),m.word,uint8_t(s.lag(0)),second);
    }
    static Bytes spelling(const State& s,unsigned l) {
        const auto& m=s.events.at(l);
        if(!m.id || m.span<2 || m.span+m.age>s.ring.size() || m.span+m.age>s.n)
            throw std::invalid_argument("complete event unavailable in history");
        Bytes x(m.span);
        for(unsigned j=0;j<m.span;++j) x[j]=uint8_t(s.lag(m.span+m.age-1-j));
        return x;
    }

    Read read(const Bytes& x,unsigned prefix=256) const {
        Read result;
        if(!tree.leaves()) { result.law.fill(uniform()); return result; }
        auto k=keys(x,prefix);
        static const Row empty;
        auto row=[&](unsigned i)->const Row& {
            auto it=rows.find(k[i]);
            return it==rows.end()?empty:it->second;
        };
        auto base=uniform();
        for(unsigned i=0;i<3;++i) base=row(i).law(base,0,prior(row(i)));
        base=apportion(UNIT,[&](unsigned j){ return base[j]; },true);
        result.law[0]=base;
        const auto& bucket=gate[band(row(2),prefix)];
        for(unsigned i=0;i<3;++i) {
            unsigned w=weight(bucket[i]);
            const auto& r=row(3+i);
            if(!w || !r.n) { result.law[1+i]=base; continue; }
            auto extra=r.law(base,0,prior(r));
            result.law[1+i]=apportion(4*UNIT,[&](unsigned b){
                return (4-w)*base[b]+w*extra[b];
            },true);
        }
        result.role=1+k[5]/stride-131000;
        result.support=row(5).n;
        result.quarters=weight(bucket[2]);
        return result;
    }
    // An exact comparison of two measured spelling rows, irrespective
    // of their learned leaf. Unknown spellings are never equal by default.
    Comparison compare(uint16_t a,uint16_t b) const {
        Comparison out;
        auto x=exact.find(a),y=exact.find(b);
        if(x!=exact.end()) out.na=sum(x->second);
        if(y!=exact.end()) out.nb=sum(y->second);
        if(out.na<4 || out.nb<4) return out;
        out.measured=true;
        auto p=x->second.begin(),q=y->second.begin();
        while(p!=x->second.end() || q!=y->second.end()) {
            unsigned u=p==x->second.end()?65536:p->first;
            unsigned v=q==y->second.end()?65536:q->first;
            auto k=std::min(u,v);
            uint64_t m=u==k?(p++)->second:0,n=v==k?(q++)->second:0;
            if(__uint128_t(m)*out.nb!=__uint128_t(n)*out.na) {
                out.a=m; out.b=n; out.witness=uint16_t(k); return out;
            }
        }
        out.equal=true;
        return out;
    }
    std::string stats() const {
        std::map<std::vector<std::pair<uint16_t,uint64_t>>,unsigned> classes;
        unsigned eligible=0;
        for(auto& entry:exact) {
            const auto& c=entry.second;
            if(sum(c)<4) continue;
            uint64_t g=0;
            for(auto p:c) g=std::gcd(g,p.second);
            std::vector<std::pair<uint16_t,uint64_t>> sig;
            for(auto p:c) sig.emplace_back(p.first,p.second/g);
            ++classes[sig]; ++eligible;
        }
        std::ostringstream o;
        o<<"pairs="<<seen<<" roles="<<leaves()<<" eligible="<<eligible
         <<" exact="<<classes.size()<<" gates=";
        for(auto& g:gate) o<<weight(g[2]);
        return o.str();
    }
    void save(std::ostream& out) const {
        write(out,seen);
        if(seen<RoleTree::sample) {
            for(auto& sample:discovery) {
                write(out,uint8_t(sample.x.size()));
                for(auto b:sample.x) write(out,b);
                write(out,sample.y);
            }
            return;
        }
        tree.save(out);
        count(out,rows.size());
        for(auto& [k,r]:rows) {write(out,k); r.save(out);}
        count(out,exact.size());
        for(auto& [k,c]:exact) {
            write(out,k); count(out,c.size());
            for(auto [y,n]:c) { write(out,y); write(out,n); }
        }
        for(auto& g:gate) for(auto& costs:g) for(auto n:costs) write(out,n);
    }
    static Transfer load(std::istream& in,uint64_t total,unsigned level,unsigned words) {
        Transfer t;
        t.seen=world::read<uint64_t>(in);
        require(t.seen<=total);
        if(t.seen<RoleTree::sample) {
            for(unsigned j=0;j<t.seen;++j) {
                auto n=world::read<uint8_t>(in);
                require(n>=(2u<<level) && n<=(level==0?6:level==1?36:216));
                Bytes x(n);
                for(auto& b:x) b=world::read<uint8_t>(in);
                t.discovery.push_back({std::move(x),world::read<uint16_t>(in)});
            }
            return t;
        }
        t.tree=RoleTree::load(in);
        require(t.leaves() && t.leaves()<=256);
        uint64_t used=t.seen-RoleTree::sample;
        auto n=sizeOf(in,std::min<uint64_t>(12*used,132000*stride));
        while(n--) {
            auto k=world::read<uint32_t>(in);
            unsigned a=k/stride;
            require(a<=65792 || (a>=66512 && a<=121551) ||
                    (a>=130000 && a<130000+t.leaves()) || (a>=131000 && a<131000+t.leaves()));
            Row r=Row::load(in);
            require(r.n && r.n<=used && t.rows.emplace(k,std::move(r)).second);
        }
        auto m=sizeOf(in,words);
        auto budget=used;
        while(m--) {
            auto word=world::read<uint16_t>(in);
            require(word && word<=words && !t.exact.count(word));
            auto& c=t.exact[word];
            auto cells=sizeOf(in,65536);
            require(cells>0);
            while(cells--) {
                auto y=world::read<uint16_t>(in);
                auto v=world::read<uint64_t>(in);
                require(v && v<=budget && c.emplace(y,v).second);
                budget-=v;
            }
        }
        for(auto& g:t.gate) for(auto& costs:g) for(auto& v:costs) {
            v=world::read<uint64_t>(in);
            require(v<=used*(24u<<16));
        }
        return t;
    }
};
} // namespace world
