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
static std::string report(const Bank& b) {
    std::ostringstream out;
    b.report(out);
    return out.str();
}
static void legacy() {
    // Revision 1 used no counters beyond completed and admitted a full
    // lane of eight narrow rosters. The stored window can still tell us
    // which milestone prevented calibration. It lacks just one positive.
    std::stringstream old;
    world::write(old,u32(0));
    world::write(old,u64(289));
    world::count(old,24);
    for(unsigned j=0;j<24;++j) {
        world::count(old,4);
        for(unsigned k=0;k<4;++k) {
            bool positive=4*j+k<19;
            world::write(old,u32(positive?65536:0));
            world::write(old,u8(positive));
        }
    }
    world::count(old,8);
    for(unsigned owner=1;owner<=8;++owner) {
        roster(owner).save(old);
        world::write(old,u64(1000));
        Views(10).save(old);
    }
    for(unsigned i=1;i<lanes;++i) world::count(old,0);
    Bank b;
    b.load(old,{},1000,1);
    assert(old.peek()==EOF && b.size()==8 && !b.tau2);
    auto first=report(b);
    assert(first.find("noise_eligible_window 24 positives 19 negatives 77")!=std::string::npos);
    assert(first.find("need_panels 0 need_positives 1 need_negatives 0")!=std::string::npos);
    assert(first.find("noise_legacy_completed 289")!=std::string::npos);
    restore(b,1000);
    assert(report(b)==first);
    Bank another=b;
    another.newSeries();
    assert(!another.size() && !another.tau2 && another.completed==289);
    assert(report(another).find("noise_eligible_window 0 positives 0 negatives 0")!=std::string::npos);
    restore(another,1000);
    assert(report(another).find("series_resets 1 discarded_panels 8")!=std::string::npos);
    for(unsigned src=1001;src<=1016;++src) {
        for(unsigned j=0;j<10;++j)
            b.observe(0,1,u8(j>=5),src,[j](const Rule&){return u64(j);});
        b.finish(src,[](Rule){assert(false);});
        if(src<1016) assert(!b.tau2);
    }
    assert(b.tau2 && b.completed==290 && b.size()==0);
    restore(b,1016);
    assert(report(b).find("noise_legacy_completed 289 eligible_since_v2 1")!=std::string::npos);
}
static void coverage() {
    Bank b;
    for(unsigned i=1;i<=8;++i) b.start(roster(i),0);
    assert(b.size()==7 && b.available(0) && !b.available(8));
    b.start(roster(0),0);
    assert(b.size()==8);
    // One narrow roster reaches the first look. Only the lane-wide roster
    // sees all eight proposal votes. All others expire without a label.
    for(unsigned src=1;src<=256;++src) {
        if(src<=8) for(unsigned j=0;j<10;++j)
            b.observe(0,src==1?1:9,u8(j>=5),src,[j](const Rule&){return u64(j);});
        b.finish(src,[](Rule){assert(false);});
        if(src==32) {
            assert(b.size()==2 && b.available(2));
            assert(report(b).find("pending_proposal 1 pending_reference 1")!=std::string::npos);
            restore(b,src);
        }
    }
    assert(b.size()==0 && b.completed==0 && !b.tau2);
    restore(b,256);
    assert(report(b).find("recycled_uncovered 6 expired_proposal 1 expired_reference 1")!=std::string::npos);
}
int main() {
    legacy();
    coverage();
    Bank b;
    auto never=[](Rule){ assert(false); };
    for (unsigned j=0;j<8;++j) b.start(roster(j),0);
    assert(b.size()==8 && !b.available(8) && !b.available(0));
    assert(b.available(257) && !b.available(contexts));
    for (unsigned s=0;s<=256;++s) {
        b.finish(s,never);
        assert(b.size()==(s<32?8u:0u));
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
    assert(report(b).find("noise_eligible_window 24 positives 48 negatives 48")!=std::string::npos);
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
    b.start(roster(257),277);
    for(unsigned i=278;i<=285;++i) {
        feed(i,1,259,false);
        b.finish(i,never);
    }
    assert(!b.size() && b.completed==24);
    assert(report(b).find("live_passes 2 live_abstentions 1")!=std::string::npos);
    auto frozen=b.tau2;
    b.start(roster(257),285);
    feed(286,1,259,false);
    b.finish(286,never); // pending live roster has one vote per member
    b.newSeries();
    restore(b,286);
    assert(!b.size() && frozen && !b.tau2 && b.completed==24);
    assert(report(b).find("need_panels 24 need_positives 20 need_negatives 20")!=std::string::npos);
    assert(report(b).find("previous_cutoff_x131072 "+std::to_string(frozen))!=std::string::npos);
    b.start(roster(257),286);
    for (unsigned i=287;i<=302;++i) {
        feed(i,1,259,true);
        b.finish(i,never);
        assert(!b.tau2 && b.completed==(i<302?24u:25u));
        if(i==294) restore(b,i);
    }
    restore(b,302);
    assert(report(b).find("noise_eligible_window 1 positives 4 negatives 0")!=std::string::npos);
    std::cout<<"bank fixtures passed\n";
}
