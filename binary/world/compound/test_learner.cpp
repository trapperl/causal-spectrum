#include "learner.h"
#include <iostream>

using namespace compound;

static Values point(unsigned a,unsigned b) {
    Values x; x.fill(unknown);
    x[0]=Id(a); x[1]=Id(b);
    return x;
}
static void arithmetic() {
    UDist weights{};
    weights[2]=weights[3]=weights[4]=1;
    auto q=grid(weights);
    require(q[2]==UNIT/3+1 && q[3]==UNIT/3 && q[4]==UNIT/3);
    require(loss(q,2)<loss(q,3));
    require(smooth(Counts{},uniform())==uniform());
    Rows raw; Labels y;
    for(unsigned j=0;j<3;++j) for(unsigned k=0;k<(j==1?8:4);++k) {
        raw.push_back(point(j,k&1));
        y.push_back(uint8_t((k%4==0)^(j==2)));
    }
    Rule r=fit({0},raw,y,prior(y),false);
    require(r.spell.size()==3 && r.roles.size()==2);
    require(r.lookup(point(0,0))==r.lookup(point(1,0)));
    require(r.lookup(point(0,0))!=r.lookup(point(2,0)));
    require(r.lookup(point(3,0))==unknown);
    require(r.spell[0].multiplicity*2==r.spell[1].multiplicity);
    require(fit({0},raw,y,prior(y),true).roles.size()==3);
    // M = ((2,0),(1,1)). D_0 is certain byte 0 and D_1 certain byte 1.
    Rows sites{point(0,0),point(0,0),point(1,0),point(1,1)};
    r=fit({0},sites,{0,0,1,1},uniform(),false);
    r.leaves=1;
    for(unsigned i=0;i<2;++i) {r.roles[i].forecast.fill(0); r.roles[i].forecast[i]=UNIT;}
    auto mixture=walk(r,sites,false,0);
    require(mixture[0][1]>=UNIT/6-2 && mixture[0][1]<=UNIT/6+2);
    for(auto& p:walk(r,sites,true,7))
        require(std::accumulate(p.begin(),p.end(),u64(0))==UNIT);
}
static void publication() {
    Model m(Mode::Full);
    Stats stats;
    Rows x; Labels y;
    for(unsigned i=0;i<block;++i) {
        x.push_back(point(i&1,(i>>1)&1));
        y.push_back(uint8_t(x.back()[0]!=x.back()[1]));
    }
    Training t(m,55,9,stats);
    require(contrasts({0,1},x,y)==std::set<Terms>{{0,1}});
    t.discover(x,y);
    require(t.choices.size()==1 && t.choices.front().jointOnly);
    require(m.nodes.empty());
    t.commit(x);
    t.publish(x,y);
    require(m.nodes.size()==1 && m.nodes.front().rule.roles.size()==2);
    auto& r=m.nodes.front().rule;
    require(r.contrast!=unknown && r.excluded<=1);
    require(r.roles.at(r.spell.at(r.contrast).role).row.front().first!=r.excluded);
    auto noJoint=fit({0,1},x,Labels(x.size(),3),uniform(),false);
    noJoint.witness();
    require(noJoint.contrast==unknown);
    // Opposite confirmation evidence must veto an apparent relation.
    Training reverse(m,56,10,stats);
    reverse.discover(x,y);
    reverse.commit(x);
    for(auto& b:y) b=1-b;
    reverse.publish(x,y);
    require(m.nodes.back().rule.fields.empty());
    require(m.predict(m.observe({}),56).depth==0);
    bool failed=false;
    try { Training invalid(m,55,9,stats); } catch(const std::logic_error&) { failed=true; }
    require(failed);
}
static void reservedRoots() {
    Model m(Mode::Full);
    Stats stats;
    m.nodes.reserve(4);
    const auto prepaid=m.bytes();
    Rows x;
    Labels y;
    for(unsigned i=0;i<block;++i) {
        x.push_back(point(i&1,(i>>1)&1));
        y.push_back(uint8_t(i&1));
    }
    // A fitted map still pays for its tables in a preallocated Node.
    Training fitFirst(m,20,1,stats);
    fitFirst.discover(x,y);
    fitFirst.commit(x);
    fitFirst.publish(x,y);
    const auto afterMap=m.bytes();
    require(afterMap>prepaid && stats.added.at(0)==afterMap-prepaid);
    for(unsigned i=1;i<4;++i) {
        Labels constant(block,uint8_t(40+i));
        Training t(m,20+i,1,stats);
        t.discover(x,constant);
        t.commit(x);
        t.publish(x,constant);
        require(m.nodes.size()==i+1 && m.nodes.back().rule.fields.empty());
        require(m.bytes()==afterMap && stats.added.at(i)==0);
        auto p=m.predict(m.observe({}),20+i);
        require(p.depth==0 && p.q[40+i]>p.q[0]);
    }
    require(prepaid+std::accumulate(stats.added.begin(),stats.added.end(),u64(0))==m.bytes());
}
static void edges() {
    // Hand-wired three-node identity chain checks version edges and cuts.
    Model m(Mode::Full);
    for(unsigned f:{0u,10u,11u}) {
        Rows rows(2);
        for(unsigned i=0;i<2;++i) {rows[i].fill(unknown); rows[i][f]=Id(i);}
        auto r=fit({uint8_t(f)},rows,{31,79},uniform(),false);
        m.annotate(r);
        m.nodes.push_back({f,uniform(),r});
    }
    Cue c{}; c[0]=1;
    auto memory=m.observe(c);
    memory.advance(4096,false);
    auto p=m.predict(memory,11);
    require(p.depth==3 && p.path==3 && p.sources==1 && p.q[79]>p.q[31]);
    for(unsigned cut:{1,2,3}) require(m.predict(m.observe(c,cut),11).depth==0);
    for(Mode mode:{Mode::One,Mode::Flat,Mode::NoText}) {
        m.mode=mode;
        require(m.predict(m.observe(c),11).depth==0);
    }
    m.mode=Mode::Expire;
    auto b=m.observe(c);
    b.advance(255,true); require(m.predict(b,11).depth==3);
    b.advance(1,true); require(m.predict(b,11).depth==0);
    require(m.observe({}).v[0]==0);
    require(m.predict(b,999).q==uniform());
    Rows raw;
    for(unsigned i=0;i<16;++i) {
        Values k{}; for(unsigned j=0;j<16;++j) k[j]=Id(i>> (j%4));
        raw.push_back(k);
    }
    auto combos=menu(raw,Mode::One,51);
    require(std::find(combos.begin(),combos.end(),Terms{10,11,12,13})!=combos.end());
    Rows original=raw;
    breakLinks(raw,91);
    require(raw!=original);
    for(unsigned j=0;j<16;++j) {
        std::multiset<Id> s,t;
        for(unsigned k=0;k<raw.size();++k) {
            s.insert(original[k][j]); t.insert(raw[k][j]);
            if(j<inputs) require(raw[k][j]==original[k][j]);
        }
        require(s==t);
    }
}
int main() {
    arithmetic(); publication(); reservedRoots(); edges();
    std::cout<<"compound learner fixtures passed\n";
}
