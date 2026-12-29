// Choose the first command. Average over ALL uniformly random later commands.
// From the prefix ending at a command, y1 on step 2 is byte 32 and y2 on
// step 3 is byte 64 (primary). There are no real intermediate observations
// available when choosing. Each goal is a separate choice on the same starts.
#include "world.h"
#include "sensors.h"
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <numeric>

namespace {
using namespace world;
constexpr unsigned starts=128, actions=5;
static_assert(sensors::Frame{}.size()+2==30,"check sensor horizons");
using Costs=std::array<uint64_t,actions>;
using Targets=std::array<Costs,2>;
enum Method { HIERARCHY, FLAT, GREEDY, METHODS };
using Choices=std::array<unsigned,METHODS>;

uint64_t seed(const std::string& s) {
    uint64_t x=0;
    auto end=s.data()+s.size();
    auto r=std::from_chars(s.data(),end,x);
    if(r.ec!=std::errc() || r.ptr!=end) throw std::invalid_argument("expected unsigned seed");
    return x;
}
unsigned distance(int x) { return unsigned(std::abs(x-128)); }
uint64_t risk(const Dist& p) {
    uint64_t mass=0, cost=0;
    for(int b=0;b<256;++b) {
        mass+=p[b];
        cost+=uint64_t(p[b])*distance(b);
    }
    if(mass!=UNIT) throw std::logic_error("invalid forecast mass");
    return cost;
}

// Follow the producer's exclusion of the initial 1,4,2 after leading rests.
// Keep only histories for which the restriction has already expired, so that
// every first command and every uniformly drawn continuation are available.
std::array<uint8_t,7> warmup(v1::Rng& controls) {
    std::array<uint8_t,7> prefix{};
    for(;;) {
        int stage=0;
        for(auto& x:prefix) {
            do {x=uint8_t(controls.below(actions));} while(stage==2 && x==2);
            if(stage==0 && x) stage=x==1?1:-1;
            else if(stage==1) stage=x==4?2:-1;
            else if(stage==2) stage=-1;
        }
        if(stage==-1) return prefix;
    }
}

struct Score {
    std::array<uint64_t,METHODS> total{};
    std::array<unsigned,METHODS> ties{}, changed{}, won{}, lost{};
    Costs fixed{};
    uint64_t best=0;
    Choices choose(const std::array<Targets,METHODS>& scores,unsigned j) {
        Choices picks{};
        for(unsigned m=0;m<METHODS;++m) {
            auto& costs=scores[m][j];
            auto it=std::min_element(costs.begin(),costs.end());
            picks[m]=unsigned(it-costs.begin()); // first in menu order on ties
            ties[m]+=std::count(costs.begin(),costs.end(),*it)>1;
        }
        return picks;
    }
    void add(const Choices& picks,const Costs& truth) {
        const auto h=picks[HIERARCHY];
        for(unsigned m=0;m<METHODS;++m) {
            total[m]+=truth[picks[m]];
            changed[m]+=h!=picks[m];
            won[m]+=truth[h]<truth[picks[m]];
            lost[m]+=truth[h]>truth[picks[m]];
        }
        for(unsigned a=0;a<actions;++a) fixed[a]+=truth[a];
        best+=*std::min_element(truth.begin(),truth.end());
    }
    void report(unsigned j) const {
        // Divide by starts * continuations for mean distance in quarter
        // pixels. Divide uniform_times_5 by five first. "best" minimizes
        // AFTER averaging over later commands, separately for each start.
        std::cout<<"horizon="<<(j?64:32)<<" coordinate="<<(j?"y2":"y1")
                 <<" continuations="<<(j?25:5)
                 <<" hierarchy="<<total[HIERARCHY]<<" flat="<<total[FLAT]
                 <<" greedy="<<total[GREEDY]<<" idle="<<fixed[0]
                 <<" uniform_times_5="<<std::accumulate(fixed.begin(),fixed.end(),uint64_t(0))
                 <<" best_fixed="<<*std::min_element(fixed.begin(),fixed.end())
                 <<" best="<<best<<" hierarchy_ties="<<ties[HIERARCHY]
                 <<" flat_ties="<<ties[FLAT]<<" greedy_ties="<<ties[GREEDY]
                 <<" vs_flat_changed="<<changed[FLAT]<<" vs_flat_won="<<won[FLAT]
                 <<" vs_flat_lost="<<lost[FLAT]<<" vs_greedy_changed="<<changed[GREEDY]
                 <<" vs_greedy_won="<<won[GREEDY]<<" vs_greedy_lost="<<lost[GREEDY]<<'\n';
    }
};
} // namespace

int main(int argc,char** argv) try {
    if(argc!=2 && argc!=4)
        throw std::invalid_argument("check_events MODEL [CONTROL_SEED NOISE_SEED]");
    const uint64_t cs=argc==4?seed(argv[2]):9477301, ns=argc==4?seed(argv[3]):9477302;
    v1::Rng controls(cs), noise(ns);
    const auto m=Model::open(argv[1]);
    if(!m.eventBytes()) throw std::invalid_argument("no event training yet");
    std::array<Score,2> scores{};
    for(unsigned trial=0;trial<starts;++trial) {
        v1::Rig rig;
        auto s=m.start();
        m.advance(s,'P');
        for(auto b:sensors::sense(rig,noise)) m.advance(s,b);
        for(auto x:warmup(controls)) {
            m.advance(s,'p'); m.advance(s,x);
            rig.push(x);
            for(auto b:sensors::sense(rig,noise)) m.advance(s,b);
        }
        m.advance(s,'p');
        std::array<Targets,METHODS> predictions{};
        for(unsigned a=0;a<actions;++a) {
            auto branch=s;
            m.advance(branch,uint8_t(a));
            for(unsigned mode:{HIERARCHY,FLAT}) {
                auto q=m.far(branch,mode);
                predictions[mode][0][a]=risk(q[1]);
                predictions[mode][1][a]=risk(q[2]);
            }
            // Greedy rolls out bytes, including any inferred framing and
            // commands. It receives no hints about the true encoding.
            for(unsigned h=1;h<=64;++h) {
                auto q=m.forecast(branch);
                if(h==32 || h==64) predictions[GREEDY][h/32-1][a]=risk(q);
                if(h<64) m.advance(branch,uint8_t(std::max_element(q.begin(),q.end())-q.begin()));
            }
        }
        const auto firstGoal=scores[0].choose(predictions,0);
        const auto secondGoal=scores[1].choose(predictions,1);
        // Each method is committed before simulation. Replay identical
        // initial conditions and noise on every branch at each depth.
        Targets costs{};
        for(unsigned a=0;a<actions;++a) {
            auto r1=rig; auto n1=noise;
            r1.push(a);
            sensors::sense(r1,n1);
            for(unsigned b=0;b<actions;++b) {
                auto r2=r1; auto n2=n1;
                r2.push(b);
                costs[0][a]+=distance(sensors::sense(r2,n2)[1]);
                for(unsigned c=0;c<actions;++c) {
                    auto r3=r2; auto n3=n2;
                    r3.push(c);
                    costs[1][a]+=distance(sensors::sense(r3,n3)[3]);
                    // Advance the master stream once per trial. The paths
                    // within this trial shared the same three noise draws.
                    if(a+1==actions && b+1==actions && c+1==actions) noise=n3;
                }
            }
        }
        scores[0].add(firstGoal,costs[0]);
        scores[1].add(secondGoal,costs[1]);
    }
    std::cout<<"starts="<<starts<<" primary_horizon=64 control_seed="<<cs<<" noise_seed="<<ns<<'\n';
    for(unsigned j=0;j<scores.size();++j) scores[j].report(j);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
