#include "model.h"
#include <cassert>
#include <sstream>
#include <iostream>
using namespace world::grow;

static void put(Model& m,unsigned c,unsigned b) {
    auto p=m.prepare(c);
    m.step(p,u8(b),1,true,m.training[c]);
}
static std::string save(const Model& m) {
    std::ostringstream out;
    m.save(out);
    return out.str();
}
static void check(const Model& m) {
    auto before=save(m);
    std::istringstream in(before);
    Model after;after.load(in);
    assert(in.peek()==EOF && save(after)==before);
    for(unsigned c=0;c<4;++c)
        assert(m.prepare(c).law.dist()==after.prepare(c).law.dist());
}
static void prefix(Model& m,unsigned x) {
    m.begin(true);put(m,1,x);
}
static void pair(Model& m,unsigned x,unsigned y) {
    prefix(m,x);put(m,2,y);m.end(true);
}
static void swaps() {
    // Four spellings, two laws. Test actual discovery, no injected fields,
    // targets, role IDs or caller assignments to the live graph.
    Model m;
    const unsigned scope=2*257;
    for(unsigned i=0;i<window;++i) pair(m,i%4,50+i%2);
    assert(m.graph.empty() && m.slots[scope].trial);
    assert(m.slots[scope].trial->r.pooled.size()==2);
    for(unsigned i=0;i<window-1;++i) pair(m,i%4,50+i%2);
    check(m);
    auto encoded=save(m);
    Model bad;
    std::istringstream in(encoded);bad.load(in);
    pair(bad,3,50); // counterexample on the final confirmation byte
    assert(bad.graph.empty() && !bad.slots[scope].trial && bad.rejected);
    pair(m,3,51);
    assert(m.graph.size()==1 && m.graph[0].owner==scope);
    // Compare two substitutions at the very same learned state. Learning
    // either prefix would change the global prior for all channels.
    Meter frozen;
    m.begin(false);m.step(m.prepare(1),0,1,false,frozen);
    auto a=m.prepare(2);
    assert(a.shared[0] && a.law.mass(50)>a.law.mass(51));
    auto dist=a.law.dist();
    // Frozen inference advances history and registers without learning a split.
    m.step(a,51,1,false,frozen);
    assert(!m.graph[0].retired && frozen.shared==1);
    // Discard this transient branch, restore from the last training prefix.
    Model continued;
    std::istringstream start(encoded);continued.load(start);
    pair(continued,3,51);
    continued.begin(false);continued.step(continued.prepare(1),2,1,false,frozen);
    auto alt=continued.prepare(2);
    assert(alt.law.dist()==dist);
    continued.end(false);
    prefix(continued,2);
    put(continued,2,50);check(continued);
    continued.end(true);
    prefix(continued,250);
    assert(continued.prepare(2).selected[0]<0);
    continued.end(true);

    // Teach another address from this firing. The two literal cues are
    // behind constant bytes. The role register is still visible to discovery.
    for(unsigned i=0;i<2*window;++i) {
        prefix(continued,i%4);
        put(continued,2,50+i%2);put(continued,2,77);put(continued,2,77);
        put(continued,1,99);
        put(continued,3,90+i%2);
        continued.end(true);
    }
    auto& ids=continued.slots[5*257].ids;
    assert(!ids.empty());
    auto child=ids.back();
    assert(continued.graph[child].depth>=2);
    prefix(continued,1);
    put(continued,2,51);put(continued,2,77);put(continued,2,77);put(continued,1,99);
    auto s=continued.prepare(3);
    assert(s.law.mass(91)>s.law.mass(90));
    put(continued,3,91);
    assert(continued.training[3].recursive && continued.training[3].cross);
    continued.end(true);
    check(continued);
    // Frozen conditioning must preserve every register and the following
    // forecast, including for a graph with recursive and cross-sensor rules.
    Model fast;
    std::istringstream frozenStart(save(continued));fast.load(frozenStart);
    fast.begin(false);continued.begin(false);
    for(auto c:{1u,2u,2u,2u,1u,3u,2u,0u}) {
        u8 b=c==1?1:c==2?51:91;
        continued.step(continued.prepare(c),b,1,false,frozen);
        fast.condition(c,b);
        assert(save(continued)==save(fast));
        for(unsigned k=0;k<4;++k)
            assert(continued.prepare(k).law.dist()==fast.prepare(k).law.dist());
    }
    continued.end(false);fast.end(false);
    pair(continued,1,50);
    assert(continued.graph[0].retired && continued.graph[child].retired);
    assert(continued.slots[scope].ids.empty() && ids.empty());
    check(continued);
}
static void invention() {
    Batch d;
    for(unsigned i=0;i<window;++i) {
        Sample s;
        s.x.fill(missing);
        s.x[0]=i&1;s.x[1]=(i>>1)&1;s.x[2]=(i>>2)&1;
        s.y=s.x[0]^s.x[1]^s.x[2];
        d.sites.push_back(s);
    }
    assert(d.witness(0,1)==7 && d.search().first.mask==7);
    for(auto& s:d.sites) s.y=s.x[0]^s.x[1];
    assert(d.search().first.mask==3);
    Trial t;
    t.n=window;t.hits=window;t.first=1;t.last=2;
    for(auto& h:t.halves){h.old=10000;h.next=1;h.separate=1;}
    assert(t.passes());
    t.r.noisy=true;
    t.r.cells.resize(10);
    t.first=2;t.last=3;
    for(auto& m:t.members) {m.n=1;m.pooled=m.direct=5;}
    assert(t.passes());
    t.members[7].direct=4;
    assert(!t.passes());
    t.members[7].direct=5;
    t.last=2;
    assert(!t.passes());
    t.last=3;
    t.halves[1].separate=0;
    assert(!t.passes());
    t.r.noisy=false;t.halves[1].old=1;
    assert(!t.passes());
}
static void limits() {
    Paths paths;
    History h;h.accept(1,10);
    auto p=paths.find(1,h);
    paths.charged=paths.budget;paths.add(p,1,20);
    assert(paths.refused && paths.nodes.empty() && paths.global.count(20));
    paths.charged=MiB;
    for(int i=0;i<9000;++i) paths.add(paths.find(1,h),1,20);
    Row a;
    for(unsigned i=0;i<64;++i) a.add(30);
    auto q=paths.law(1,paths.find(1,h),&a,nullptr);
    assert(q.mass(30)>q.mass(20));
}
int main() {
    limits();invention();swaps();
    std::cout<<"growth and continuation fixtures passed\n";
}
