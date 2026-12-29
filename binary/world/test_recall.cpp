#include "world.h"
#include <cassert>
#include <iostream>
#include <random>
#include <sstream>

using namespace world;
static State from(const Bytes& b) {
    State s;
    for(auto v:b) s.accept(v,0);
    return s;
}
static void law(const Dist& q) {
    assert(std::accumulate(q.begin(),q.end(),uint64_t(0))==UNIT);
    assert(*std::min_element(q.begin(),q.end())>0);
}
static std::string save(const Model& m,bool core=false) {
    std::ostringstream out;
    m.save(out,core);
    return out.str();
}
static Model restore(const std::string& b) {
    std::istringstream in(b);
    return Model::load(in);
}
static void addresses() {
    auto u=uniform();
    for(auto bytes:{Bytes{},Bytes{0},Bytes{0,255},Bytes{0,1,255,2,3}}) {
        auto r=Recall::readout(from(bytes),u);
        assert(!r.length && !r.matches);
    }
    auto r=Recall::readout(from({0,255,71,6,255,8,0,255}),u);
    assert(r.length==2 && r.matches==1 && r.copy[71]==UNIT && r.nearest==6);
    auto a=Recall::readout(from({10,88,10,42,10}),u);
    assert(a.matches==2 && a.copy[42]==UNIT/2 && a.copy[88]==UNIT/2);
    Bytes x{10,88};
    x.insert(x.end(),100,0);
    x.insert(x.end(),{10,42,10});
    auto d=Recall::readout(from(x),u);
    assert(d.copy[88]==d.copy[42] && d.recent[42]==uint64_t(UNIT)*4/5);
    assert(d.recent[88]==UNIT-d.recent[42]);
    auto equal=Recall::readout(from(Bytes(400,255)),u);
    assert(equal.length==32 && equal.nearest==1 && equal.copy[255]==UNIT);
    for(auto mode:{Recall::Local,Recall::Match,Recall::Recent,Recall::Both}) {
        d.mix={40,12};
        law(Recall::combine(u,d,mode));
    }
    Bytes old{45,89};
    old.insert(old.end(),256,0); old.push_back(45);
    assert(!Recall::readout(from(old),u).length);
}
static void inContext() {
    // Fit mixture strengths on random two-byte cues. Query new bindings
    // without updating either the weighting table or any byte counts.
    Recall learner;
    std::mt19937_64 rng(999);
    auto prompt=[](uint8_t a,uint8_t b,uint8_t y) {
        return from({a,b,y,254,255,254,a,b});
    };
    auto base=uniform();
    for(int j=0;j<192;++j) {
        uint8_t y=uint8_t(20+rng()%100);
        auto view=Recall::readout(prompt(1+rng()%8,10+rng()%8,y),base);
        learner.observe(base,view,y);
    }
    int hits=0,changed=0;
    for(int j=0;j<100;++j) {
        uint8_t y=uint8_t(130+j);
        for(bool change:{false,true}) {
            auto v=Recall::readout(prompt(120,121,change?uint8_t(y+1):y),base);
            v.mix=learner.choose(v,Recall::Both);
            assert(v.mix.copy>0);
            auto q=Recall::combine(base,v,Recall::Both);
            law(q);
            if(std::max_element(q.begin(),q.end())==q.begin()+y) ++(change?changed:hits);
        }
    }
    assert(hits==100 && !changed && learner.observations()==192);
}
static void retainedPeriod() {
    Edits e;
    State s;
    auto show=[&](uint8_t x) {
        e.learn(s,e.locate(s,true),x);
        s.accept(x,0);
    };
    for(int i=0;i<48;++i) {
        show(183);
        for(int j=0;j<13;++j) show(7);
    }
    // The same byte then appears frequently at other spacings. Global
    // counts cease to qualify the original record for discovery.
    for(int i=0;i<600;++i) {
        show(183);
        for(int j=0;j<2+i%10;++j) show(6);
    }
    State prefix=from({183,7,7,7,7,7,7,7,7,7,7,7,7,7,183,7,7,7,7});
    assert(e.locate(prefix).period==0);
    auto verify=[&](const Edits& rules) {
        auto a=rules.locate(prefix,true);
        assert(a.marker==183 && a.period==14 && a.slot==5);
        auto fx=rules.forecast(prefix,a);
        assert(fx.n>=8 && fx.hits>fx.n/2 && fx.value==7);
        auto mismatch=from({183,7,7,7,7,7,7,7,7,7,7,7,7,7,183,8,8,8,8});
        assert(!rules.forecast(mismatch,rules.locate(mismatch,true)).n);
    };
    verify(e);
    std::stringstream io;
    e.save(io); verify(Edits::load(io));
}
static void endToEnd() {
    std::mt19937_64 rng(82);
    Model m;
    for(unsigned j=0;j<310;++j) {
        uint8_t a=rng()%16,b=20+rng()%8,y=50+rng()%128;
        for(auto x:Bytes{a,b,y,250,251,a,b,y,252}) {
            auto q=m.forecast();
            law(q);
            assert(m.learn(x)==q[x]);
        }
    }
    auto old=save(m,true);
    auto flat=restore(old);
    assert(old.substr(0,8)=="CSWORLD1" && save(flat)==old);
    auto snap=save(m);
    auto n=restore(snap);
    assert(snap.substr(0,8)=="CSWORLD4" && snap==save(n));
    auto enabled=m.forecast();
    m.useRecall(false);
    assert(m.forecast()==flat.forecast());
    m.useRecall(true);
    assert(enabled==m.forecast());
    int changed=0;
    for(int j=0;j<160;++j) {
        uint8_t a=rng()%16,b=20+rng()%8,y=50+rng()%128;
        auto s=m.continued(m.start(),{a,b,y,250,251,a,b});
        auto f=m.explain(s);
        assert(f.beforeRecall==flat.forecast(s));
        changed+=f.q!=f.beforeRecall;
        assert(f.q==n.forecast(s));
    }
    assert(changed>0 && save(m)==snap);
    for(int j=0;j<384;++j) {
        uint8_t x=uint8_t(rng());
        assert(m.learn(x)==n.learn(x));
        flat.learn(x);
    }
    assert(save(m)==save(n) && save(flat,true)==save(m,true));
    // A different absolute clock is irrelevant if the entire read set is
    // identical. Use a frozen model trained only on this short prefix.
    Model small;
    small.learn(1); small.learn(2);
    auto p=small.continued(small.start(),Bytes(300,99));
    auto v=small.continued(small.start(),Bytes(407,99));
    assert(small.residual(p,small.retained())==small.residual(v,small.retained()));
    assert(small.forecast(p)==small.forecast(v));
}
int main() {
    addresses(); inContext(); retainedPeriod(); endToEnd();
    std::cout<<"recall checks passed\n";
}
