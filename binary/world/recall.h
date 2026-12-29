#pragma once
#include "state.h"
#include <numeric>

namespace world {

// Two causal readouts over the same ordered bytes already in State.
// No mutable cache can leak an answer from another query or rollout.
class Recall {
public:
    enum Mode { Plain, Match, Recent, Local, Both, Unguarded };
    struct Mix { unsigned copy=0,local=0; };
    struct Read {
        Dist copy{}, recent{}, local{};
        unsigned length=0, matches=0, nearest=0, cell=0;
        Mix mix;
    };
private:
    static constexpr unsigned cells=6*5*2*2;
    // The grid includes the existing predictor, without any rounding change.
    static const std::vector<Mix>& grid() {
        static const auto g=[] {
            std::vector<Mix> v;
            for(unsigned c:{0,1,4,12,24,40,56,60})
                for(unsigned l:{0,1,4,12,24,40,56,60})
                    if(c+l<=60) v.push_back({c,l});
            return v;
        }();
        return g;
    }
    struct Cell {
        uint64_t n=0;
        std::vector<uint64_t> losses;
    };
    std::vector<Cell> table=std::vector<Cell>(cells);
    uint64_t examples=0;
    static unsigned vote(unsigned distance) {
        return distance<=16?8:distance<=64?4:distance<=128?2:1;
    }
    static Dist normalize(const Dist& counts,uint32_t n) {
        Dist p{};
        uint64_t rem=0;
        for(unsigned i=0;i<256;++i) {
            uint64_t v=uint64_t(counts[i])*UNIT+rem;
            p[i]=uint32_t(v/n);
            rem=v%n;
        }
        return p;
    }
    static unsigned bin(unsigned score) {
        return score<UNIT/8?0:score<UNIT/2?1:score<7*UNIT/8?2:score<63*UNIT/64?3:4;
    }
    // Cumulative integer mass at a byte boundary. Compute the same exact
    // rounded likelihood when fitting one byte as when issuing all 256.
    static uint32_t cdf(unsigned p,unsigned h,unsigned l,Mix m) {
        if(!(m.copy|m.local)) return p;
        uint64_t sum=uint64_t(64-m.copy-m.local)*p+uint64_t(m.copy)*h+uint64_t(m.local)*l;
        return uint32_t((sum*(UNIT-256))>>30);
    }
    static uint32_t cost(uint32_t p) {
        static const auto lut=[] {
            std::array<uint32_t,65536> v{};
            for(unsigned i=1;i<v.size();++i) v[i]=(24u<<16)-log2q(i);
            return v;
        }();
        return p<lut.size()?lut[p]:(24u<<16)-log2q(p);
    }
public:
    uint64_t observations() const { return examples; }
    // Query = now's suffix. A key ending d bytes back has value lag(d-1),
    // the real byte immediately after it. Longest matches tie rather than
    // letting a large number of weak matches swamp a strong one.
    static Read readout(const State& s,const Dist& base) {
        Read r;
        unsigned n=unsigned(std::min<uint64_t>(s.n,s.ring.size()));
        if(!n) return r;
        uint32_t localTotal=0,nearTotal=0;
        for(unsigned d=1;d<=n;++d) {
            auto b=s.lag(d-1);
            unsigned w=vote(d);
            r.local[b]+=w; localTotal+=w;
            if(d==n || s.lag(d)!=s.lag(0)) continue;
            unsigned length=1;
            while(length<32 && length+d<n && s.lag(length)==s.lag(d+length)) ++length;
            if(length<r.length) continue;
            if(length>r.length) {
                r.copy.fill(0); r.recent.fill(0);
                r.length=length; r.matches=0; nearTotal=0; r.nearest=d;
            }
            ++r.matches;
            ++r.copy[b]; r.recent[b]+=w; nearTotal+=w;
        }
        r.local=normalize(r.local,localTotal);
        if(r.matches) {
            r.copy=normalize(r.copy,r.matches);
            r.recent=normalize(r.recent,nearTotal);
        }
        auto best=std::max_element(base.begin(),base.end());
        unsigned length=r.length<4?r.length:r.length<8?4:5;
        unsigned agrees=r.matches && r.copy[best-base.begin()]>=UNIT/2;
        r.cell=((length*5+bin(*best))*2+agrees)*2+(r.matches>1);
        return r;
    }
    Mix choose(const Read& r,Mode how) const {
        auto& cell=table[r.cell];
        if(how==Plain || cell.n<16) return {};
        uint64_t best=cell.losses[0];
        Mix winner{};
        for(size_t i=1;i<grid().size();++i) {
            Mix m=grid()[i];
            if((!r.matches || how==Local) && m.copy) continue;
            if((how==Match || how==Recent) && m.local) continue;
            // Match is the same induction mechanism with flat tie weights.
            size_t k=how==Match?i+grid().size():i;
            uint64_t penalty=uint64_t((m.copy!=0)+(m.local!=0))*(5u<<16);
            uint64_t score=cell.losses[k]+penalty;
            if(score<best) {best=score;winner=m;}
        }
        return winner;
    }
    static Dist combine(const Dist& base,const Read& r,Mode how) {
        if(!(r.mix.copy|r.mix.local)) return base;
        auto& h=how==Match?r.copy:r.recent;
        uint32_t p=0,c=0,l=0,last=0;
        Dist out{};
        for(unsigned i=0;i<256;++i) {
            p+=base[i]; c+=h[i]; l+=r.local[i];
            auto x=cdf(p,c,l,r.mix);
            out[i]=1+x-last;
            last=x;
        }
        return out;
    }
    void observe(const Dist& base,const Read& r,uint8_t y) {
        auto& cell=table.at(r.cell);
        if(!cell.n) cell.losses.resize(grid().size()*2);
        ++examples; ++cell.n;
        auto prefix=[&](const Dist& p){return std::accumulate(p.begin(),p.begin()+y,0u);};
        unsigned b=prefix(base), l=prefix(r.local);
        auto add=[&](const Dist& h,size_t start) {
            unsigned c=prefix(h);
            for(size_t j=0;j<grid().size();++j) {
                Mix m=grid()[j];
                if(!r.matches && m.copy) continue;
                auto lo=cdf(b,c,l,m);
                auto hi=cdf(b+base[y],c+h[y],l+r.local[y],m);
                cell.losses[start+j]+=cost(hi-lo+unsigned((m.copy|m.local)!=0));
            }
        };
        add(r.recent,0);
        add(r.copy,grid().size());
    }
    void save(std::ostream& out) const {
        write(out,examples);
        for(auto& c:table) {
            write(out,c.n);
            for(auto v:c.losses) write(out,v);
        }
    }
    static Recall load(std::istream& in,uint64_t seen) {
        Recall r;
        uint64_t left=r.examples=read<uint64_t>(in);
        if(left>seen) throw std::runtime_error("invalid recall clock");
        for(auto& c:r.table) {
            c.n=read<uint64_t>(in);
            if(c.n>left) throw std::runtime_error("invalid recall count");
            left-=c.n;
            if(c.n) c.losses.resize(grid().size()*2);
            for(auto& x:c.losses) {
                x=read<uint64_t>(in);
                if(x>c.n*(24u<<16)) throw std::runtime_error("invalid recall loss");
            }
        }
        if(left) throw std::runtime_error("missing recall samples");
        return r;
    }
};
} // namespace world
