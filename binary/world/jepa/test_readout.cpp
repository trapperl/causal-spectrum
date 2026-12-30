#include "readout.h"
#include <cassert>
#include <iostream>
#include <numeric>
#include <sstream>

using world::jepa::Readout;
using world::UNIT;
using Bits=std::array<uint32_t,32>;

static Bits constant(uint32_t v) { Bits q;q.fill(v);return q; }
static void verify(const world::Dist& d) {
    assert(*std::min_element(d.begin(),d.end())>0);
    assert(std::accumulate(d.begin(),d.end(),uint64_t(0))==UNIT);
}
static std::string snapshot(const Readout& r) {
    std::ostringstream out;r.save(out);return out.str();
}
template<class F>
static void reject(F f) {
    bool threw=false;
    try {f();} catch(const std::runtime_error&){threw=true;}
    assert(threw);
}
int main() {
    Readout r;
    Bits p=constant(0),q=constant(65536);
    assert(r.law(0,0,p)==world::uniform());
    r.add(0,0,{1,1,1});
    auto first=r.law(0,0,p);
    // An unsupported bit value falls back to the lane marginal.
    assert(first==r.law(0,0,q) && first[1]==UNIT-255);
    r.add(0,UINT32_MAX,{255});
    unsigned scale=UNIT-256;
    for(uint32_t v:{0u,1u,999u,16384u,32768u,65535u,65536u}) {
        auto d=r.law(0,0,constant(v));
        verify(d);
        assert(d[1]==1+uint64_t(scale)*(65536-v)/65536);
        assert(d[255]==2+scale-d[1]);
    }
    p[31]=65536;
    assert(r.law(0,0,p)[255]==1+scale/32);
    assert(r.law(0,0,constant(16384))[1]==1+scale*3/4);
    r.add(1,0,{10,20,30,10,20,30});
    for(unsigned i=0;i<3;++i) assert(r.law(1,i,p)[10+i*10]==UNIT-255);
    assert(r.law(2,0,q)==world::uniform());
    r.add(2,0,{8,9,8,9,8});
    assert(r.law(2,0,q)[8]==UNIT-255 && r.law(2,1,p)[9]==UNIT-255);
    for(unsigned i=0;i<200;++i) {
        std::vector<uint8_t> sample;
        for(unsigned j=0;j<=i;++j) sample.push_back(uint8_t(3*i+11*j));
        r.add(1,uint32_t(i*0x9e3779b9u),sample);
    }
    const auto data=snapshot(r);
    Readout other;
    std::istringstream in(data);other.load(in);
    assert(in.peek()==EOF && snapshot(other)==data);
    for(unsigned i=0;i<3;++i) {
        for(unsigned j=0;j<32;++j) p[j]=(i*567+j*8529)%65537;
        auto d=other.law(1,i,p);
        verify(d);
        assert(r.law(1,i,p)==d);
    }
    assert(snapshot(other)==data);
    reject([&]{other.law(3,0,q);});
    reject([&]{other.law(2,2,q);});
    reject([&]{other.law(0,0,constant(65537));});
    reject([&]{other.add(3,0,{});});
    for(unsigned i=0;i<3;++i) {
        auto bad=data;
        if(i==0) bad[0]=0;
        if(i==1) bad.pop_back();
        if(i==2) bad[4+256*4]=1; // positive count exceeds total for byte zero
        std::istringstream broken(bad);
        reject([&]{other.load(broken);});
        assert(snapshot(other)==data);
    }
    std::cout<<"latent readout fixtures passed\n";
}
