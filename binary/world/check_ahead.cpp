// Four independent one-action goals on the same visible histories.
// Primary goal: center the second bob horizontally (byte 3 after a command).
// Offsets refer to bytes of ONE sensor frame, never multiple control steps.
#include "query.h"
#include "sensors.h"
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <numeric>

namespace {
using namespace world;
using Risks = std::array<uint64_t,5>;
constexpr unsigned starts=256;

uint64_t seed(const std::string& s) {
    uint64_t v{};
    auto end=s.data()+s.size();
    auto r=std::from_chars(s.data(),end,v);
    if(r.ec!=std::errc() || r.ptr!=end) throw std::invalid_argument("expected unsigned seed");
    return v;
}
uint64_t distance(int x) { return unsigned(std::abs(x-128)); }
uint64_t risk(const Dist& p) {
    uint64_t mass=0, cost=0;
    for(int b=0;b<256;++b) {
        mass+=p[b];
        cost+=uint64_t(p[b])*distance(b);
    }
    if(mass!=UNIT) throw std::logic_error("invalid forecast mass");
    return cost;
}
unsigned choose(const Risks& r) {
    return unsigned(std::min_element(r.begin(),r.end())-r.begin()); // lowest action wins ties
}
struct Score {
    uint64_t direct=0, greedy=0, idle=0, uniformSum=0, best=0;
    unsigned changes=0, wins=0, losses=0;
    void add(unsigned a,unsigned b,const Risks& costs) {
        direct+=costs[a]; greedy+=costs[b]; idle+=costs[0];
        uniformSum+=std::accumulate(costs.begin(),costs.end(),uint64_t(0));
        best+=*std::min_element(costs.begin(),costs.end());
        changes+=a!=b; wins+=costs[a]<costs[b]; losses+=costs[a]>costs[b];
    }
};
// plan() certifies winners using unrounded bounds under the frozen model.
// If inconclusive, use the highest displayed lower bound, breaking ties
// by menu order. Such choices are separate from true planner ties.
struct BeamScore {
    unsigned certified=0, unresolved=0, ties=0, lowerTies=0;
    uint64_t cost=0;
    unsigned changed=0, directWins=0, directLosses=0;
    unsigned select(const Plan& p) {
        if(p.winner>=0) {
            ++certified;
            return unsigned(p.winner);
        }
        const auto& v=p.options;
        if(p.tie) {
            ++ties;
            auto tied=std::max_element(v.begin(),v.end(),
                [](const Outcome& a,const Outcome& b){return a.lower<b.lower;});
            return unsigned(tied-v.begin());
        }
        ++unresolved;
        auto best=std::max_element(v.begin(),v.end(),
            [](const Outcome& a,const Outcome& b){return a.lo<b.lo;});
        if(std::count_if(v.begin(),v.end(),
            [&](const Outcome& o){return o.lo==best->lo;})>1) ++lowerTies;
        return unsigned(best-v.begin());
    }
    void add(unsigned direct,unsigned selected,const Risks& costs) {
        cost+=costs[selected];
        changed+=direct!=selected;
        directWins+=costs[direct]<costs[selected];
        directLosses+=costs[direct]>costs[selected];
    }
};
} // namespace

int main(int argc,char** argv) try {
    if(argc!=2 && argc!=4)
        throw std::invalid_argument("check_ahead MODEL [CONTROL_SEED NOISE_SEED]");
    const uint64_t cs=argc==4?seed(argv[2]):9476301, ns=argc==4?seed(argv[3]):9476302;
    v1::Rng controls(cs), noise(ns);
    const auto m=Model::open(argv[1]);
    if(!m.aheadBlocks()) throw std::invalid_argument("no multi-byte training yet");
    std::array<Score,4> scores{};
    const std::vector<Bytes> menu{{0},{1},{2},{3},{4}};
    Dist utility{};
    for(int x=0;x<256;++x) utility[x]=UNIT-uint32_t(distance(x))*(UNIT/128);
    BeamScore beam;
    for(unsigned i=0;i<starts;++i) {
        v1::Rig rig;
        auto s=m.start();
        m.advance(s,'P');
        for(auto b:sensors::sense(rig,noise)) m.advance(s,b);
        for(int j=0;j<7;++j) {
            auto a=uint8_t(controls.below(5));
            m.advance(s,'p'); m.advance(s,a);
            rig.push(a);
            for(auto b:sensors::sense(rig,noise)) m.advance(s,b);
        }
        m.advance(s,'p');
        std::array<Risks,4> direct{}, greedy{}, costs{};
        for(unsigned a=0;a<5;++a) {
            auto branch=s;
            m.advance(branch,uint8_t(a));
            const auto future=m.ahead(branch);
            for(unsigned k=0;k<4;++k) {
                auto q=m.forecast(branch);
                if(!k && q!=future[0]) throw std::logic_error("first byte changed");
                direct[k][a]=risk(future[k]);
                greedy[k][a]=risk(q);
                m.advance(branch,uint8_t(std::max_element(q.begin(),q.end())-q.begin()));
            }
        }
        // Lock every choice before asking the external simulator for any
        // outcome. Give all branches the same noise and initial state.
        std::array<unsigned,4> a{}, b{};
        for(unsigned k=0;k<4;++k) {
            a[k]=choose(direct[k]); b[k]=choose(greedy[k]);
        }
        unsigned selected=beam.select(plan(m,s,menu,2,utility,8));
        for(unsigned j=0;j<5;++j) {
            auto other=rig;
            auto mic=noise;
            other.push(int(j));
            auto frame=sensors::sense(other,mic);
            for(unsigned k=0;k<4;++k) costs[k][j]=distance(frame[k]);
        }
        for(unsigned k=0;k<4;++k) scores[k].add(a[k],b[k],costs[k]);
        beam.add(a[2],selected,costs[2]);
    }
    std::cout<<"starts="<<starts<<" control_seed="<<cs<<" noise_seed="<<ns<<'\n';
    constexpr const char* names[]={"x1","y1","x2","y2"};
    for(unsigned k=0;k<4;++k) {
        auto& r=scores[k];
        std::cout<<"horizon="<<k+1<<" coordinate="<<names[k]
                 <<" direct="<<r.direct<<" greedy="<<r.greedy<<" idle="<<r.idle
                 <<" uniform_times_5="<<r.uniformSum<<" best="<<r.best
                 <<" changed="<<r.changes<<" won="<<r.wins<<" lost="<<r.losses<<'\n';
    }
    std::cout<<"beam=8 horizon=3 distance="<<beam.cost<<" certified="<<beam.certified
             <<" unresolved="<<beam.unresolved<<" ties="<<beam.ties
             <<" unresolved_lo_ties="<<beam.lowerTies<<" changed="<<beam.changed
             <<" direct_won="<<beam.directWins<<" direct_lost="<<beam.directLosses<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
