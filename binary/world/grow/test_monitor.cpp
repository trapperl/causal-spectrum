#include "model.h"
#include <cassert>
#include <sstream>
#include <iostream>

using namespace world::grow;

static Rule signalMap() {
    Rule r;
    r.owner=257;
    r.input.push_back(Field{1,0});
    for(u16 i=0;i<2;++i) {
        Cell c;
        c.key=i;
        for(unsigned j=0;j<64;++j) c.raw.add(40+i);
        r.cells.push_back(c);
    }
    r.exact();
    return r;
}
static void observe(Model& m,unsigned c,u8 b) {
    m.step(m.prepare(c),b,1,true,m.training[c]);
}
static void prefix(Model& m) {
    m.begin(true);
    observe(m,0,0);
}
static std::string encode(const Model& m) {
    std::ostringstream out;m.save(out);return out.str();
}
static void admission() {
    Model m;
    // Even a long, persuasive discovery record can't confirm its own row.
    prefix(m);m.stage(signalMap());
    for(unsigned i=0;i<window;++i) observe(m,1,40);
    assert(m.slots[257].trial && m.slots[257].trial->n==0);
    m.end(true);prefix(m);
    for(unsigned i=0;i<window;++i) observe(m,1,40);
    assert(m.slots[257].trial && m.slots[257].trial->n==window/2);
    assert(m.slots[257].ids.empty());
    m.end(true);prefix(m);
    for(unsigned i=0;i<window/2;++i) observe(m,1,40);
    assert(!m.slots[257].trial); // A useful map still needs both strict wins.
}

static void guard() {
    Model m;
    m.append(signalMap());
    // A child predicts in another channel from the signal, without
    // requiring the parent's own byte forecast to be accepted.
    auto child=signalMap();child.owner=2*257;child.input={{0,4}};child.depth=2;
    m.append(std::move(child));
    prefix(m);
    for(unsigned i=0;i<32;++i) observe(m,1,7);
    assert(m.monitors[0].with>m.monitors[0].without);
    assert(!m.monitors[0].suspended);
    m.end(true);
    assert(!m.monitors[0].suspended);
    prefix(m);
    for(unsigned i=0;i<4;++i) observe(m,1,7);
    auto snapshot=encode(m);
    Model loaded;
    std::istringstream in(snapshot);loaded.load(in);
    assert(snapshot==encode(loaded));
    for(Model* q:{&m,&loaded}) {
        for(unsigned i=0;i<12;++i) observe(*q,1,7);
        assert(!q->monitors[0].suspended);
        q->end(true);
        assert(q->monitors[0].suspended && q->monitors[0].windows==1);
        prefix(*q);
        auto p=q->prepare(1);
        assert(p.selected[0]<0);
        assert(p.law.dist()==q->paths.law(1,p.path,nullptr,nullptr).dist());
        observe(*q,1,7);
        assert(q->graph[0].signal==0 && q->prepare(2).selected[0]==1);
        q->end(true);
    }
    assert(encode(m)==encode(loaded));
    std::istringstream checked(encode(m));
    Model q;q.load(checked);
    assert(q.monitors[0].suspended && q.monitors[0].last==2);
    auto frozen=encode(q);Meter meter;
    q.begin(false);q.step(q.prepare(0),0,1,false,meter);
    q.step(q.prepare(1),40,1,false,meter);q.end(false);
    assert(frozen==encode(q));
}
static void compare() {
    Model m;m.append(signalMap());
    auto b=signalMap();b.owner=257+7+1;m.append(b);
    prefix(m);observe(m,1,7);
    auto p=m.prepare(1);
    assert(p.selected[0]==0 && p.selected[1]==1);
    auto base=loss(m.paths.law(1,p.path,nullptr,nullptr).mass(40));
    auto other=loss(m.paths.law(1,p.path,p.rows[0],nullptr).mass(40));
    auto old=m.rawSinceUpgrade[1].bits;
    observe(m,1,40);
    assert(m.monitors[1].without==other);
    assert(m.rawSinceUpgrade[1].bits==old+base);
    m.end(true);
    m.stage(signalMap());
    m.newSeries();
    assert(!m.monitors[0].hits && !m.slots[257].trial && m.graph.size()==2);
}
int main() {
    Monitor ok;
    for(unsigned s=1;s<=2;++s)
        for(unsigned i=0;i<4;++i) {ok.observe(s,2,10,8);ok.close();}
    assert(!ok.suspended && !ok.hits && ok.windows==1);
    for(unsigned s=3;s<=4;++s)
        for(unsigned i=0;i<4;++i) {ok.observe(s,2,10,1);ok.close();}
    assert(ok.suspended && ok.windows==2);
    Model m;m.append(signalMap());prefix(m);
    auto fallback=loss(m.prepare(1).law.mass(40));
    auto other=signalMap();other.cells[0].raw.add(7);other.rebuild();
    m.append(other);observe(m,1,40);
    assert(m.monitors[1].fallback==fallback && m.monitors[1].without!=fallback);
    admission();guard();compare();
    std::cout<<"cross-recording admission and monitoring fixtures passed\n";
}
