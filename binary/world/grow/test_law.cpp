#include "law.h"
#include <iostream>
#include <sstream>

using world::UNIT;
using world::Dist;
using world::grow::Law;
using world::grow::Row;

static void check(bool ok) {
    if(!ok) throw std::logic_error("byte law fixture failed");
}
template<class Error,class F> static void rejects(F f) {
    try { f(); } catch(const Error&) { return; }
    throw std::logic_error("byte law accepted invalid input");
}
static Row from(std::initializer_list<std::pair<uint8_t,uint32_t>> entries) {
    std::stringstream io;
    world::write(io,uint16_t(entries.size()));
    for(const auto& e:entries) {
        world::write(io,e.first);
        world::write(io,e.second);
    }
    return Row::load(io);
}
static void verifyRow(const Row& row,const Dist& counts) {
    std::stringstream io;
    row.save(io);
    auto saved=Row::load(io);
    check(row.bytes()==saved.bytes());
    uint32_t sum=0;
    for(unsigned b=0;b<256;++b) {
        check(row.prefix(b)==sum && saved.prefix(b)==sum);
        check(row.count(b)==counts[b] && saved.count(b)==counts[b]);
        sum+=counts[b];
    }
    check(row.total()==sum && saved.total()==sum);
    check(row.prefix(256)==sum && saved.prefix(256)==sum);
    check(row.equivalent(saved)==(sum!=0));
}
static Dist reference(const Row& r,const Dist& parent) {
    // Independent dense, 128-bit cumulative arithmetic in state.h.
    if(!r.total()) return parent;
    return world::apportion(uint64_t(UNIT)*(r.total()+8),
        [&](unsigned b){return uint64_t(UNIT)*r.count(b)+8ull*parent[b];},true);
}
static void verifyLaw(const Law& law,const Dist& expected) {
    const auto q=law.dist();
    check(q==expected);
    uint32_t ticket=0;
    for(unsigned b=0;b<256;++b) {
        check(q[b]>0 && law.mass(b)==q[b]);
        check(law.draw(ticket)==b);
        ticket+=q[b];
        check(law.draw(ticket-1)==b);
    }
    check(ticket==UNIT);
}
static void rowsAndLaws() {
    Law law;
    Row empty,sparse,dense;
    Dist counts{};
    verifyRow(empty,counts);
    check(!empty.equivalent(empty));
    law.push(empty);
    auto p=world::uniform();
    verifyLaw(law,p);
    for(unsigned b:{255u,8u,0u,8u,29u,0u,0u,192u,128u,127u,26u,255u}) {
        sparse.add(b);
        ++counts[b];
        verifyRow(sparse,counts);
    }
    check(from({{0,1},{128,3}}).equivalent(from({{0,2},{128,6}})));
    check(!from({{0,1},{128,3}}).equivalent(from({{0,3},{128,1}})));
    check(!from({{0,1},{128,3}}).equivalent(from({{0,1},{129,3}})));
    counts.fill(0);
    for(unsigned n=256;n>0;--n) {
        dense.add(n-1);
        ++counts[n-1];
    }
    dense.add(0); ++counts[0];
    dense.add(255); ++counts[255];
    verifyRow(dense,counts);
    const auto limit=from({{255,UNIT}});
    for(unsigned i=0;i<16;++i) {
        const Row& r=i%3==0?sparse:i%3==1?dense:limit;
        law.push(r);
        law.push(empty);
        p=reference(r,p);
        verifyLaw(law,p);
    }
    rejects<std::length_error>([&]{law.push(sparse);});
    rejects<std::out_of_range>([&]{law.draw(UNIT);});
    rejects<std::out_of_range>([&]{law.mass(256);});
    rejects<std::out_of_range>([&]{sparse.add(256);});
    rejects<std::out_of_range>([&]{sparse.count(256);});
    rejects<std::out_of_range>([&]{sparse.prefix(257);});
}
static void rescale() {
    auto r=from({{0,UNIT-2},{255,1}});
    r.add(0);
    check(r.prefix(255)==UNIT-1 && r.total()==UNIT);
    {
        Law law;
        law.push(r);
        verifyLaw(law,reference(r,world::uniform()));
    }
    r.add(88);
    Dist counts{};
    counts[0]=UNIT/2;
    counts[88]=counts[255]=1;
    verifyRow(r,counts);
    auto full=from({{255,UNIT}});
    full.add(255);
    check(full.count(255)==UNIT/2+1 && full.total()==UNIT/2+1);
}
static void badRows() {
    rejects<std::runtime_error>([]{from({{10,0}});});
    rejects<std::runtime_error>([]{from({{10,2},{10,3}});});
    rejects<std::runtime_error>([]{from({{9,3},{7,2}});});
    rejects<std::runtime_error>([]{from({{10,UNIT},{18,1}});});
    rejects<std::runtime_error>([]{
        std::stringstream io;
        world::write(io,uint16_t(257));
        Row::load(io);
    });
    rejects<std::runtime_error>([]{
        std::stringstream io;
        world::write(io,uint16_t(1));
        world::write(io,uint8_t(14));
        Row::load(io);
    });
}
int main() {
    rowsAndLaws(); rescale(); badRows();
    std::cout<<"grow byte law fixtures passed\n";
}
