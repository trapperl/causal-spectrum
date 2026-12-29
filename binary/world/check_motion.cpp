// Development integration check. Only the existing external environment
// sees the simulator's real-valued state. The model gets sensor bytes.
#include "query.h"
#include "sensors.h"
#include <iostream>
#include <cstdlib>

using namespace world;
static void observe(const Model& m, State& s, const sensors::Frame& frame) {
    for(auto b:frame) m.advance(s,b);
}
static int mode(const Dist& q) {
    return int(std::max_element(q.begin(),q.end())-q.begin());
}
static int error(int x){ return std::abs(x-128); }

int main(int argc,char** argv) try {
    if(argc!=2 && argc!=4 && argc!=5)
        throw std::invalid_argument("check_motion MODEL [CONTROL_SEED NOISE_SEED [both|plain|unguarded]]");
    auto m=Model::open(argv[1]);
    if(argc==5) {
        std::string mode=argv[4];
        if(mode=="plain") m.useRecall(Recall::Plain);
        else if(mode=="unguarded") m.useRecall(Recall::Unguarded);
        else if(mode!="both") throw std::invalid_argument("unknown ablation");
    }
    std::vector<Bytes> menu{{0},{1},{2},{3},{4}};
    Dist goal{};
    for(int x=0;x<256;++x) goal[x]=UNIT-uint32_t(error(x))*(UNIT/128);
    v1::Rng controls(argc>=4?std::stoull(argv[2]):67271), noise(argc>=4?std::stoull(argv[3]):38173);
    int cases=0, direct=0, full=0, persistence=0, velocity=0;
    int decisions=0, chosen=0, rest=0, best=0, closed=0, idle=0, ties=0;
    for(int e=0;e<64;++e) {
        v1::Rig r;
        auto s=m.start();
        m.advance(s,'P');
        auto f=sensors::sense(r,noise);
        observe(m,s,f);
        int last=0;
        for(int j=0;j<7;++j) {
            int a=controls.below(5);
            m.advance(s,'p'); m.advance(s,uint8_t(a));
            r.push(a);
            last=f[0];
            f=sensors::sense(r,noise);
            observe(m,s,f);
        }
        auto resting=r;
        auto rn=noise;
        for(int t=0;t<8;++t) {
            m.advance(s,'p');
            // Commit before asking the simulator. Repeat using only the
            // actually observed branch as evidence for the next decision.
            const auto p=plan(m,s,menu,0,goal);
            int action=p.winner;
            if(action<0) { action=0; ++ties; }
            if(!t) {
                int optimal=256;
                for(int a=0;a<5;++a) {
                    auto pred=m.explain(m.continued(s,menu[a]));
                    auto other=r; auto mic=noise;
                    other.push(a);
                    int x=sensors::sense(other,mic)[0];
                    full+=std::abs(x-mode(pred.q));
                    direct+=std::abs(x-mode(pred.basic));
                    persistence+=std::abs(x-f[0]);
                    velocity+=std::abs(x-(2*int(f[0])-last));
                    ++cases;
                    if(a==action) chosen+=error(x);
                    if(!a) rest+=error(x);
                    optimal=std::min(optimal,error(x));
                }
                best+=optimal;
            }
            m.advance(s,uint8_t(action));
            r.push(action);
            auto observed=sensors::sense(r,noise);
            observe(m,s,observed);
            resting.push(0);
            closed+=error(observed[0]);
            idle+=error(sensors::sense(resting,rn)[0]);
            ++decisions;
        }
    }
    // Totals, all in quarter pixels. These matched branches are correlated.
    std::cout<<"branches="<<cases<<" absolute_error="<<full<<" before_relation="<<direct
             <<" repeat="<<persistence<<" constant_velocity="<<velocity<<'\n'
             <<"starts=64 first_action_distance="<<chosen<<" first_rest_distance="<<rest
             <<" hindsight_best_distance="<<best<<'\n'
             <<"decisions="<<decisions<<" closed_distance="<<closed<<" idle_distance="<<idle
             <<" ties="<<ties<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
