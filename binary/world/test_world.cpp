#include "query.h"
#include <cassert>
#include <iostream>
#include <sstream>

using namespace world;
static int best(const Dist& d) {return int(std::max_element(d.begin(),d.end())-d.begin());}
static std::string snapshot(const Model& m) {
    std::ostringstream out;
    m.save(out);
    return out.str();
}
static Model restore(const std::string& data) {
    std::istringstream in(data);
    return Model::load(in);
}
static void checkLaw(const Dist& d) {
    assert(std::accumulate(d.begin(),d.end(),uint64_t(0))==UNIT);
    assert(*std::min_element(d.begin(),d.end())>0);
}
static void continuation() {
    std::mt19937_64 rng(404);
    Model m;
    for(int i=0;i<1357;++i) {
        auto p=m.forecast();
        checkLaw(p);
        uint8_t b=i%4?uint8_t(i%11):uint8_t(rng());
        assert(m.learn(b)==p[b]);
    }
    auto saved=snapshot(m);
    auto n=restore(saved);
    assert(snapshot(n)==saved);
    for(int i=0;i<920;++i) {
        uint8_t b=i%5?uint8_t(i%11):uint8_t(rng());
        assert(m.forecast()==n.forecast());
        assert(m.learn(b)==n.learn(b));
    }
    assert(snapshot(m)==snapshot(n));
    auto before=snapshot(m);
    generate(m,m.state(),40,rng);
    complete(m,m.state(),{255,-1,17},8);
    assert(before==snapshot(m));
    for(auto data:{saved.substr(0,saved.size()/2),saved+"x"}) {
        bool rejected=false;
        try { restore(data); } catch(const std::exception&) { rejected=true; }
        assert(rejected);
    }
    assert(m.classes().parts() && m.classes().questions().size());
    m.boundary();
    assert(!m.state().n && m.observations()==2277);
    checkLaw(m.forecast());
}
static void growth() {
    Model m;
    Bytes data;
    for(int i=0;i<1000;++i) { data.push_back(uint8_t(i%3)); m.learn(data.back()); }
    auto recovered=m.dictionary().expansion(m.state().part);
    std::cout<<"reused phrase length "<<recovered.size()<<'\n';
    assert(recovered.size()>64);
    assert(std::equal(recovered.rbegin(),recovered.rend(),data.rbegin()));
    auto s=m.continued(m.start(),data);
    assert(s.part==m.state().part);
}
static void hiddenGroup() {
    // The four bits are interleaved with independent distractors. Every
    // smaller subset is uninformative. Only the stream reaches the model.
    Model m;
    std::mt19937_64 r(3);
    for(int repeat=0;repeat<40;++repeat) {
        std::array<int,16> order{};
        std::iota(order.begin(),order.end(),0);
        for(int i=15;i>0;--i) std::swap(order[i],order[r()%(i+1)]);
        for(int k:order) {
            uint8_t y=0;
            for(int j=0;j<4;++j) {
                auto v=uint8_t((k>>j)&1);
                m.learn(uint8_t(20+r()%140)); m.learn(v);
                y^=v;
            }
            m.learn(231); m.learn(uint8_t(180+y));
        }
    }
    const auto& d=m.discovery(231);
    std::cout<<"four hidden inputs "<<d.variable().describe()<<'\n';
    assert(d.enabled() && d.variable().arity==4);
    for(int k=0;k<16;++k) {
        Bytes prompt;
        int y=180;
        for(int j=0;j<4;++j) {
            uint8_t v=(k>>j)&1;
            prompt.push_back(202+j); prompt.push_back(v);
            y^=v;
        }
        prompt.push_back(231);
        auto f=m.explain(m.continued(m.start(),prompt));
        assert(best(f.law[MEMORY])==y && best(f.q)==y);
    }
}
static void delayedAction() {
    Model m;
    std::mt19937_64 r(8);
    for(int e=0;e<750;++e) {
        uint8_t cue=r()&1,action=r()&1;
        m.learn(250); m.learn(cue);
        int n=9+int(r()%32);
        for(int j=0;j<n;++j) m.learn(uint8_t(20+r()%130));
        m.learn(uint8_t(240+action));
        m.learn(uint8_t(cue==action?200:201));
    }
    auto n=restore(snapshot(m));
    Dist goal{};
    goal[200]=UNIT;
    for(int cue=0;cue<2;++cue) {
        State s=n.start();
        n.advance(s,250); n.advance(s,uint8_t(cue));
        for(int j=0;j<4096;++j) n.advance(s,uint8_t(20+(j*17)%130));
        auto p=plan(n,s,{{240},{241}},0,goal);
        std::cout<<"delayed cue "<<cue<<" choice "<<p.winner<<" via "
                 <<n.discovery(240+cue).variable().describe()<<'\n';
        assert(p.winner==cue);
        auto f=n.explain(n.continued(s,{uint8_t(240+cue)}));
        assert(best(f.q)==200 && best(f.law[MEMORY])==200);
        assert(f.weight[MEMORY]>UNIT/2);
    }
}
static void transfer() {
    // Only the motion relation is shared. New cue, new value range and
    // no observations of the answers in this range during fitting.
    Model m;
    std::mt19937_64 r(18);
    for(int j=0;j<650;++j) {
        uint8_t x=uint8_t(r()%55),a=r()&1;
        m.learn(150); m.learn(x); m.learn(223+a); m.learn(uint8_t(x+(a?7:3)));
    }
    int direct=0, prior=0;
    for(int x=80;x<120;++x) for(int a=0;a<2;++a) {
        auto s=m.continued(m.start(),{151,uint8_t(x),uint8_t(223+a)});
        auto f=m.explain(s);
        direct+=best(f.q)==x+(a?7:3);
        prior+=best(f.law[PART])==x+(a?7:3);
    }
    std::cout<<"translated relation "<<direct<<"/80, phrase alone "<<prior<<"/80\n";
    assert(direct==80 && !prior);
}
static void indexedChanges() {
    Model m;
    std::mt19937_64 rng(731);
    // Different alphabet, 23 slots, two reserved header bytes. Register
    // 2 names a source. Register 4 names a destination. Payload starts at
    // offset 5. The old source takes the value 173.
    Bytes block(23);
    for(unsigned j=0;j<23;++j) block[j]=uint8_t(63+j);
    int correct=0, proposed=0;
    for(int e=0;e<460;++e) {
        int from=int(rng()%12),to=12+int(rng()%11);
        // Refresh one independent input so that an indirect rule has to
        // copy a varying value. Reveal it in the preceding full block.
        int refresh=(from+1)%12;
        if(e && block[from]==173) {
            for(int j=0;j<12;++j) if(block[j]!=173) { from=j; break; }
        }
        for(auto b:Bytes{237,244,uint8_t(from),246,uint8_t(to)}) m.learn(b);
        block[to]=block[from]; block[from]=173;
        if(refresh==from) refresh=(refresh+1)%12;
        block[refresh]=uint8_t(40+rng()%100);
        for(int j=0;j<23;++j) {
            if(e>=400 && j==to) {
                auto f=m.explain(m.state());
                proposed+=f.edit.target==4 && f.edit.source==2 && f.edit.bias==5;
                assert(f.protectedRead && f.q==f.beforeRecall);
                correct+=best(f.q)==block[j];
            }
            m.learn(block[j]);
        }
    }
    std::cout<<"indexed edits "<<proposed<<" learned, "<<correct<<"/60 correct\n";
    assert(proposed==60 && correct==60);
    auto n=restore(snapshot(m));
    assert(n.forecast()==m.forecast());
}
static void congruence() {
    Model m;
    for(auto b:Bytes{2,3,4,2,3,4}) m.learn(b);
    Bytes a(300,7), b=a;
    a[0]=1; b[0]=2;
    State x=m.continued(m.start(),a), y=m.continued(m.start(),b);
    auto held=m.retained();
    assert(x.after!=y.after && m.residual(x,held)==m.residual(y,held));
    Dist u{}; u[1]=UNIT;
    auto p=plan(m,m.start(),{a,b},0,u);
    assert(p.tie && p.reused==1 && p.forecasts==1);
    for(int i=0;i<300;++i) {
        assert(m.forecast(x)==m.forecast(y));
        m.advance(x,uint8_t(i)); m.advance(y,uint8_t(i));
        assert(m.residual(x,held)==m.residual(y,held));
    }
}
int main() {
    continuation(); growth(); hiddenGroup(); delayedAction(); transfer();
    indexedChanges(); congruence();
    std::cout<<"continuous world checks passed\n";
}
