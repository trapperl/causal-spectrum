#include "encoder.h"
#include <cassert>
#include <iostream>
#include <sstream>
#include <string>

using world::jepa::Encoder;
using Bytes=std::vector<uint8_t>;

static std::string snapshot(const Encoder& e) {
    std::ostringstream out;
    e.save(out);
    return out.str();
}
static std::string stats(const Encoder& e) {
    std::ostringstream out;
    e.info(out);
    return out.str();
}
template<class F>
static void reject(F f) {
    bool failed=false;
    try { f(); }
    catch(const std::runtime_error&) { failed=true; }
    assert(failed);
}
static void two(Encoder& e,bool reverse) {
    // Both spellings 10 and 11 occur only in the first context, with
    // deliberately different frequency. All three sensors align despite
    // large differences in the number of observations.
    for(unsigned i=0;i<2;++i) {
        auto j=reverse?1-i:i;
        auto c=reverse?(j?1u:123456789u):j;
        e.add(0,j?Bytes{20,21,21}:Bytes{10,11,11},c);
        e.add(1,Bytes(300,uint8_t(j?70:60)),c);
        e.add(2,Bytes(70000,uint8_t(j?170:160)),c);
    }
    e.fit();
}
static void shared() {
    Encoder e;
    reject([&]{e.fit();});
    reject([&]{e.encode(1,{2});});
    reject([&]{e.add(3,{2},5);});
    two(e,false);
    auto a=e.encode(0,{10}), b=e.encode(0,{20});
    assert(a!=b);
    assert(e.encode(0,{11})==a && e.encode(0,{21})==b);
    assert(e.encode(1,{60,60,60})==a && e.encode(1,{70,70,70})==b);
    assert(e.encode(2,Bytes(70000,160))==a && e.encode(2,Bytes(70000,170))==b);
    assert(e.encode(0,{11,10})==a); // ordered pair never seen
    assert(e.encode(0,{10,255,11})==a);
    assert(e.supported(0,{10,255,11})==2);
    assert(!e.supported(0,{255}) && !e.encode(0,{255}) && !e.encode(0,{}));
    assert(stats(e).find("collapsed 1")==std::string::npos);
    reject([&]{e.fit();});
    reject([&]{e.add(0,{10},1);});
    reject([&]{e.encode(3,{});});

    auto bytes=snapshot(e);
    Encoder other;
    two(other,true);
    assert(snapshot(other)==bytes); // no ordinal or insertion-order effect
    std::istringstream in(bytes);
    Encoder restored;
    restored.load(in);
    assert(in.peek()==EOF && snapshot(restored)==bytes && stats(restored)==stats(e));
    assert(restored.encode(0,{10})==a && restored.encode(2,{170,170})==b);
    for(unsigned choose=0;choose<3;++choose) {
        auto bad=bytes;
        if(choose==0) bad[0]=0;
        if(choose==1) bad.pop_back();
        if(choose==2) bad[bad.size()-1]=char(255); // out-of-range vector coordinate
        std::istringstream stream(bad);
        Encoder tmp;
        reject([&]{tmp.load(stream);});
    }
}
static void adjacency() {
    // Same byte histogram, different adjacent-pair laws.
    Encoder e;
    e.add(0,{1,1,2,2},42);
    e.add(0,{1,2,1,2},11);
    e.fit();
    assert(e.encode(0,{1,1,2,2})!=e.encode(0,{1,2,1,2}));
    assert(!e.supported(1,{1}) && !e.encode(1,{1}));
}
static void collapse() {
    Encoder e;
    for(unsigned j=0;j<3;++j) {
        e.add(0,{},j);
        e.add(1,{255,0,127},j);
        e.add(2,{3,2},j);
    }
    e.fit();
    assert(!e.encode(1,{255,0,127}));
    assert(e.supported(1,{255,0,127})==3 && e.supported(1,{0,127,255})==0);
    assert(stats(e).find("directions 0")!=std::string::npos);
    assert(stats(e).find("distinct_codes 1 largest_count 3 collapsed 1")!=std::string::npos);
}
static void fullRank() {
    Encoder e;
    for(unsigned i=0;i<40;++i) {
        e.add(0,{uint8_t(i)},i);
        e.add(2,{uint8_t(100+i),0},i);
    }
    e.fit();
    assert(stats(e).find("directions 32")!=std::string::npos);
    assert(stats(e).find("active_bits 32")!=std::string::npos);
    for(unsigned i=0;i<40;++i)
        assert(e.encode(0,{uint8_t(i)})==e.encode(2,{uint8_t(100+i),0}));
}
int main() {
    shared();adjacency();collapse();fullRank();
    std::cout<<"shared encoder fixtures passed\n";
}
