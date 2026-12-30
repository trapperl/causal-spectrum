#include "views.h"
#include <cassert>
#include <iostream>
#include <sstream>

using world::grow::Views;
static std::string dump(const Views& v) {
    std::ostringstream out;
    v.save(out);
    return out.str();
}
static Views restore(const Views& v) {
    const auto data=dump(v);
    std::istringstream in(data);
    auto next=Views::load(in);
    assert(dump(next)==data && next.samples==v.samples);
    assert(next.chosen.ids==v.chosen.ids && next.chosen.strength==v.chosen.strength);
    return next;
}
static void feed(Views& v,bool flip=false) {
    for (unsigned j=0;j<10;++j) v.observe(j,uint8_t((j>=5)^flip));
}

int main() {
    assert(restore(Views()).n==0);
    Views v(10);
    // One clip with many sites counts once. Calibration requires 16 clips.
    for (unsigned clip=1;clip<=16;++clip) {
        for (unsigned i=0;i<30;++i) feed(v,clip>8);
        v=restore(v);
        assert(v.finish(0)==(clip==16));
        assert(v.chosen.k==0);
        if (clip<16) assert(v.samples.empty());
        v=restore(v);
    }
    assert(v.samples.size()==4);
    for (auto p:v.samples) assert(p.first>65000 && p.second);
    assert(v.finish(0) && v.samples.size()==4);

    // Earlier arrivals must not alter an already collected first view.
    Views live(10);
    for (unsigned clip=0;clip<8;++clip) {
        for (unsigned j=0;j<9;++j) live.observe(j,clip?7:uint8_t(j>=5));
        assert(!live.finish(120000));
        live=restore(live);
    }
    live.observe(9,1);
    assert(live.finish(120000));
    assert(live.chosen.k==2 && live.samples.empty());
    for (unsigned i=0;i<10;++i) assert(live.chosen.ids[i]==(i>=5));
    live=restore(live);

    Views abstain(10);
    for (unsigned i=0;i<8;++i) {
        for (unsigned j=0;j<10;++j) for (uint8_t y:{0,1,2}) abstain.observe(j,y);
        assert(abstain.finish(1)==(i==7));
        abstain=restore(abstain);
    }
    assert(abstain.chosen.k==0 && abstain.samples.empty());

    bool rejected=false;
    try {
        auto data=dump(abstain);
        data.pop_back();
        std::istringstream in(data);
        Views::load(in);
    } catch (const std::runtime_error&) { rejected=true; }
    assert(rejected);
    std::cout<<"view fixtures passed\n";
}
