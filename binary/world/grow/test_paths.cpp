#include "context.h"
#include <cassert>
#include <iostream>
#include <sstream>

using namespace world::grow;
using Small=SuffixTable<MiB+65536>;
using world::write;

// The same table and pressure logic as the full learner. Shrink only the
// allowance so every edge of the allocator can be exercised in a fixture.
static std::string legacy() {
    std::ostringstream out;
    Row row;
    row.add(11);
    for(unsigned i=0;i<lanes+1;++i) row.save(out);
    write(out,u64(937));
    write(out,u64(327)); // 136 bytes left, smaller than one new node
    for(unsigned i=0;i<327;++i) {
        auto parent=i<256?2:lanes+1;
        write(out,(u64(parent)<<8)|(i%256));row.save(out);
    }
    return out.str();
}
static std::string save(const Small& t) {
    std::ostringstream out;
    t.save(out);
    return out.str();
}
static void reload(const Small& t,Small& other) {
    std::istringstream in(save(t));
    other.load(in);
    assert(in.peek()==EOF && save(other)==save(t));
    assert(other.charged==t.charged && other.index.size()==t.index.size());
}
static void malformed(const Small& t) {
    std::istringstream in(save(t));
    Small other;
    try {other.load(in);}
    catch(const std::runtime_error&) {return;}
    assert(false);
}
static void churn(Small& t,History h) {
    u32 x=31;
    for(unsigned i=0;i<25000;++i) {
        x=1664525*x+1013904223;
        u8 b=i%128<40?7:u8(x>>24);
        auto p=t.find(1,h);
        std::array<u32,Small::limit> old{};
        for(unsigned j=0;j<p.used;++j) old[j]=p.at[j]->count(b);
        t.add(p,1,b);
        auto after=t.find(1,h);
        assert(after.used>=p.used);
        for(unsigned j=0;j<p.used;++j) assert(after.at[j]->count(b)==old[j]+1);
        h.accept(1,b);
        assert(t.charged<=t.budget);
    }
}
int main() {
    Small t;
    std::istringstream in(legacy());
    t.load(in,1);
    assert(in.peek()==EOF && t.charged==t.budget-136);
    assert(t.legacyRefused==937 && !t.refused && !t.deniedUpdates && !t.evicted);
    History h;
    h.accept(1,0);h.accept(1,0);
    auto p=t.find(1,h);
    assert(p.used==2);
    auto before=save(t);
    auto q=t.law(1,p,nullptr,nullptr).dist();
    assert(q[11]>q[99] && before==save(t));
    // Both existing nodes must accept a novel outcome on the first update
    // of a saturated old file. Reading it alone never evicts anything.
    t.add(p,1,99);
    assert(t.evicted && t.spare!=t.none && !t.deniedUpdates);
    auto found=t.find(1,h);
    assert(found.used==2);
    for(unsigned j=0;j<2;++j)
        assert(found.at[j]->count(99)==1 && found.at[j]->count(11)==1);
    Small copy;
    reload(t,copy);
    auto head=copy.spare;
    auto link=copy.nodes[head].links;
    copy.nodes[head].links=head;
    malformed(copy); // cycle in vacant slots
    copy.nodes[head].links=link;
    auto key=copy.nodes[0].key;
    copy.nodes[0].key=(u64(lanes+1)<<8)|235;
    malformed(copy); // cyclic ancestry
    copy.nodes[0].key=(u64(head+lanes+1)<<8)|235;
    malformed(copy); // vacant parent
    copy.nodes[0].key=key;
    churn(t,h);churn(copy,h);
    assert(save(copy)==save(t) && !t.deniedUpdates && t.refused && t.evicted>1000);
    Small reloaded;
    reload(t,reloaded);
    // Even an impossible ledger must stop rather than censor new outcomes.
    Small broken;
    broken.add(broken.find(1,h),1,11);
    broken.charged=broken.budget;
    try {broken.add(broken.find(1,h),1,99);assert(false);}
    catch(const std::runtime_error&) {assert(broken.deniedUpdates==1);}
    std::cout<<"suffix pressure and revision-1 continuation fixtures passed\n";
}
