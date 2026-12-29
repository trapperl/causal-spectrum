#pragma once
#include "state.h"

namespace world {
// Invent a coordinate system from repeated transitions. Candidate predictors
// are the identity, a delayed value and a linear continuation. A learned
// row models the entire signed error modulo 256, including multimodality.
// The trigger itself is a repeated byte pair. No records, clocks or action
// IDs are passed in. A separate contest with the existing law uses ONLY
// later bytes, never the examples that chose the coordinate system.
class Relation {
    static constexpr unsigned batch=64;
    struct Example {
        std::array<uint8_t,256> past;
        uint8_t y;
    };
    std::vector<Example> sample;
    uint32_t observed=0, deadline=96;
    uint16_t lag=0;
    bool linear=false;
    Row residual;
    uint32_t weight=UNIT/2;

    static unsigned offset(const Example& e, unsigned d, bool second) {
        if(!d) return 0;
        auto x=e.past[d-1];
        return second?uint8_t(2*x-e.past[2*d-1]):x;
    }
    void discover() {
        static const auto costs=[] {
            std::array<uint32_t,batch+1> a{};
            for(unsigned i=1;i<=batch;++i) a[i]=i*log2q(i);
            return a;
        }();
        auto loss=[&](unsigned d,bool second) {
            std::array<unsigned,256> count{};
            int64_t score=costs[batch]+(d?(9<<16):0);
            for(auto& e:sample) {
                auto& v=count[uint8_t(e.y-offset(e,d,second))];
                if(!v) score+=2<<16;
                score+=int64_t(costs[v])-costs[v+1]; ++v;
            }
            return score;
        };
        auto best=loss(0,false);
        unsigned delay=0;
        bool second=false;
        for(unsigned d=1;d<=256;++d) for(int order=1;order<=2;++order) {
            if(d*order>256) continue;
            auto score=loss(d,order==2);
            if(score<best){ best=score; delay=d; second=order==2; }
        }
        if(delay!=lag || linear!=second) {
            lag=uint16_t(delay);
            linear=second;
            weight=UNIT/2;
            residual=Row{};
            if(lag) for(auto& e:sample) residual.add(uint8_t(e.y-offset(e,lag,linear)));
        }
        std::vector<Example>().swap(sample);
    }
    unsigned origin(const State& s) const {
        unsigned x=s.lag(lag-1);
        return linear?uint8_t(2*x-s.lag(2*lag-1)):x;
    }
public:
    unsigned delay() const { return lag; }
    unsigned order() const { return lag?1+unsigned(linear):0; }
    uint32_t trust() const { return lag?weight:0; }
    uint32_t support() const { return residual.n; }
    bool usable(const State& s) const { return lag && s.n>=lag*order(); }
    Dist predict(const State& s,const Dist& back) const {
        return residual.law(back,origin(s),4);
    }
    void learn(const State& s,uint8_t y,const Dist& basic) {
        if(usable(s)) {
            auto p=predict(s,basic);
            uint64_t a=uint64_t(weight)*p[y], b=uint64_t(UNIT-weight)*basic[y];
            // Fixed-share update retains both hypotheses across regime changes.
            weight=UNIT/256+uint32_t(__uint128_t(a)*(UNIT-UNIT/128)/(a+b));
            residual.add(uint8_t(y-origin(s)));
        }
        if(s.n<256) return;
        ++observed;
        if(observed>deadline-batch) {
            Example e;
            for(unsigned i=0;i<256;++i) e.past[i]=uint8_t(s.lag(i));
            e.y=y;
            sample.push_back(e);
        }
        if(observed==deadline) {
            discover();
            if(observed>=(1u<<30)) { observed=0; deadline=96; }
            else deadline+=std::min<uint32_t>(4096,deadline);
        }
    }
    void save(std::ostream& out) const {
        write(out,observed); write(out,deadline); write(out,lag);
        write(out,uint8_t(linear)); write(out,weight); residual.save(out);
        count(out,sample.size());
        for(auto& e:sample) {
            out.write(reinterpret_cast<const char*>(e.past.data()),256);
            write(out,e.y);
        }
    }
    static Relation load(std::istream& in) {
        Relation r;
        r.observed=read<uint32_t>(in); r.deadline=read<uint32_t>(in);
        r.lag=read<uint16_t>(in); auto l=read<uint8_t>(in);
        r.linear=l!=0; r.weight=read<uint32_t>(in);
        r.residual=Row::load(in);
        auto n=sizeOf(in,batch-1);
        if(r.observed>=r.deadline || r.deadline<96 || r.deadline-r.observed>4096 ||
           r.weight>=UNIT || !r.weight || l>1 || r.lag*(l+1)>256 ||
           bool(r.lag)!=bool(r.residual.n) ||
           n!=batch-std::min<unsigned>(batch,r.deadline-r.observed))
            throw std::runtime_error("invalid relation");
        r.sample.resize(n);
        for(auto& e:r.sample) {
            in.read(reinterpret_cast<char*>(e.past.data()),256);
            e.y=read<uint8_t>(in);
        }
        return r;
    }
};
} // namespace world
