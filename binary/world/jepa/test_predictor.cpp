#include "predictor.h"
#include <cassert>
#include <iostream>
#include <sstream>
#include <string>

using namespace world::jepa;
static std::string save(const Predictor& m) {
    std::ostringstream out;
    m.save(out);
    return out.str();
}
static std::string info(const Predictor& m) {
    std::ostringstream out;
    m.info(out);
    return out.str();
}
static Predictor load(const std::string& data) {
    std::istringstream in(data);
    Predictor m;
    m.load(in);
    assert(in.peek()==EOF);
    return m;
}
static void bad(std::string d) {
    try {load(d);assert(false);}
    catch(const std::runtime_error&) {}
}
static Inputs xpair(unsigned i) {
    return {uint32_t(i&1)<<19,uint32_t((i>>1)&1)<<27,0,0,0};
}
static uint32_t answer(unsigned i) {
    return (i&1)^((i>>1)&1) ? UINT32_MAX : 0;
}
static uint64_t square(uint32_t p,uint32_t y) {
    int64_t e=int64_t(p)-65536*int64_t(y);
    return uint64_t(e*e);
}
static void exact() {
    Predictor m;
    auto empty=save(m);
    for(unsigned k=0;k<4;++k) {
        auto q=m.predict(xpair(k));
        assert(q==m.prior());
        for(auto p:q) assert(p==32768);
    }
    assert(save(m)==empty);
    for(unsigned i=0;i<512;++i) m.observe(xpair(i),answer(i));
    assert(m.predict(xpair(0))==m.predict(xpair(3)));
    assert(m.predict(xpair(1))==m.predict(xpair(2)));
    auto snapshot=save(m);
    for(unsigned i=0;i<4;++i) {
        auto q=m.predict(xpair(i)),prior=m.prior();
        for(unsigned b=0;b<32;++b) {
            auto y=answer(i)&1;
            assert(prior[b]==32768 && q[b] && q[b]<65536);
            assert(square(q[b],y)*20<square(prior[b],y));
        }
    }
    assert(save(m)==snapshot && snapshot==save(load(snapshot)));
    assert(info(m).find("joint_roots 32 ")!=std::string::npos);
    bad(snapshot.substr(0,snapshot.size()-1));
    snapshot[0]=3;bad(snapshot);
}
static void grouped() {
    Predictor m;
    for(unsigned i=0;i<5000;++i) m.observe(xpair(i),answer(i),100);
    // Packet repetition in a single recording cannot confirm its own block.
    assert(m.predict(xpair(0))==m.prior() && m.predict(xpair(1))==m.prior());
    try {m.observe({},1,9);assert(false);}
    catch(const std::runtime_error&) {}
    Predictor other;
    for(unsigned g=0;g<16;++g)
        for(unsigned i=0;i<8;++i) other.observe(xpair(i),answer(i),g);
    other.observe(xpair(0),answer(0),16);
    assert(other.predict(xpair(0))==other.prior()); // no completed forward group
    for(unsigned g=16;g<32;++g)
        for(unsigned i=0;i<8;++i) other.observe(xpair(i),~answer(i),g);
    assert(other.predict(xpair(1))==other.prior()); // candidate fails out of group
}
static uint32_t word(uint32_t& state) {
    state^=state<<13;state^=state>>17;state^=state<<5;
    return state;
}
static uint32_t target(const Inputs& x) {
    unsigned a=x[0]&1,b=(x[1]>>12)&1,c=(x[2]>>10)&1,d=(x[3]>>5)&1,e=x[4]>>31;
    return (a^b) | (c<<1) | (d<<2) | (e<<3) | ((a?d:e)<<4);
}
static void stream() {
    Predictor m;
    uint32_t state=91285;
    auto next=[&](){Inputs x;for(auto& u:x) u=word(state);return x;};
    auto feed=[&](Predictor& p,unsigned start,unsigned end){
        for(unsigned i=start;i<end;++i) {
            Inputs x=next();
            p.observe(x,target(x),i/8);
        }
    };
    // Split before the sample is full, inside a recording. Then continue
    // past reservoir replacement and refresh boundaries in both copies.
    feed(m,0,4066);
    Predictor restored=load(save(m));
    auto rs=state;
    feed(m,4066,11500);
    state=rs;
    feed(restored,4066,11500);
    assert(save(m)==save(restored) && info(m)==info(restored));
    assert(save(m).size()<240*1024);
    assert(info(m).find("observations 11500 groups 1438 sampled_groups 512 ")!=std::string::npos);
    assert(info(m).find("refinements 0\n")==std::string::npos);
    uint64_t error[5]{},base[5]{};
    for(unsigned i=0;i<1000;++i) {
        auto x=next();
        auto q=m.predict(x),prior=m.prior();
        assert(q==restored.predict(x));
        for(auto p:q) assert(p>0 && p<65536);
        for(unsigned j=0;j<5;++j) {
            error[j]+=square(q[j],(target(x)>>j)&1);
            base[j]+=square(prior[j],(target(x)>>j)&1);
        }
    }
    for(unsigned j=0;j<5;++j) assert(error[j]*4<base[j]);
}
int main() {
    exact();grouped();stream();
    std::cout<<"joint representation predictor fixtures passed\n";
}
