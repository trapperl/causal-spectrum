#include "watch.h"
#include <cassert>
#include <iostream>
#include <sstream>

using namespace world::grow;
static Rule roster(unsigned scope) {
    Rule r;
    r.owner=scope; r.input.push_back(Field{});
    for (unsigned j=0;j<10;++j) {
        Cell c; c.key=j; c.raw.add(11); c.raw.add(u8(22+j));
        r.cells.push_back(std::move(c));
    }
    r.exact();
    return r;
}
static void restore(Bank& b,u64 source) {
    std::stringstream buf;
    b.save(buf);
    Bank tmp;
    tmp.load(buf,{},source);
    std::ostringstream check;
    tmp.save(check);
    assert(buf.str()==check.str());
    b=std::move(tmp);
}
int main() {
    Bank b;
    auto never=[](Rule){ assert(false); };
    for (unsigned j=0;j<8;++j) b.start(roster(j),0);
    assert(b.size()==8 && !b.available(8) && !b.available(0));
    assert(b.available(257) && !b.available(contexts));
    for (unsigned s=0;s<=256;++s) {
        b.finish(s,never);
        if (s<256) assert(b.size()==8);
    }
    assert(!b.size() && !b.completed);
    for (unsigned lane=0;lane<4;++lane)
        for (unsigned i=1;i<=6;++i) b.start(roster(lane*257+i),257);
    b.start(roster(4*257),257); // will have no coverage when the cutoff freezes
    auto feed=[&](unsigned src,unsigned lane,unsigned specific,bool two) {
        for (unsigned j=0;j<10;++j)
            b.observe(lane,specific,u8(two && j>=5),src,[j](const Rule&){return u64(j);});
    };
    for (unsigned s=257;s<=273;++s) {
        for (unsigned lane=0;lane<4;++lane)
            for (unsigned i=1;i<=6;++i) feed(s,lane,257*lane+i,i<=3);
        if (s==268) restore(b,s);
        b.finish(s,never);
        if (s<273) assert(b.tau2==0 && !b.completed && b.size()==25);
    }
    assert(b.tau2>0 && b.completed==24 && !b.size());
    restore(b,274);
    unsigned staged=0;
    b.start(roster(257),274);
    b.start(roster(259),274);
    feed(274,1,259,true);
    b.finish(274,never); // no evidence from discovery itself
    feed(275,1,258,true); // only the generic scope matches
    restore(b,275);
    auto check=[&](Rule r) {
        assert(r.noisy && r.pooled.size()==2 && r.pooled[0].total()==10);
        assert(r.owner==(staged?259u:257u));
        for (unsigned j=0;j<10;++j) assert(r.cells[j].id==(j>=5));
        ++staged;
    };
    b.finish(275,check);
    assert(staged==1 && b.size()==1);
    feed(276,1,259,true);
    b.finish(276,check);
    assert(staged==2 && !b.size() && b.completed==24);
    restore(b,277);
    std::cout<<"bank fixtures passed\n";
}
