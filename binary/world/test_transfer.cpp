#include "world.h"
#include <cassert>
#include <iostream>
#include <numeric>
#include <sstream>

using namespace world;

static std::string dump(const Transfer& t) {
    std::ostringstream out;
    t.save(out);
    return out.str();
}
static Transfer reload(const Transfer& t) {
    auto bytes=dump(t);
    std::istringstream in(bytes);
    auto copy=Transfer::load(in,t.observations(),0,5);
    assert(in.peek()==std::char_traits<char>::eof() && dump(copy)==bytes);
    return copy;
}

// Every spelling has uniform first and second marginals on {0,255}.
// Only their joint law distinguishes copying the first byte from flipping it.
static void joint() {
    const Bytes words[]={{10,1,80,81},{10,2,80,81},{11,1,80,81},{11,2,80,81}};
    Transfer t;
    auto add=[&](unsigned i,uint8_t first) {
        t.add(words[i],uint16_t(i+1),first,i<2?first:uint8_t(255-first));
    };
    for(unsigned i=0;i<RoleTree::sample;++i) {
        if(i==RoleTree::sample-1) {
            t=reload(t);
            assert(!t.leaves() && !t.read(words[0]).role);
        }
        add((i/2)%4,i%2?255:0);
    }
    assert(t.leaves()==2 && t.path(words[0]).find("pair=")!=std::string::npos);
    assert(t.role(words[0])==t.role(words[1]) && t.role(words[0])!=t.role(words[2]));
    // Discovery must not also populate the evidence used for estimation.
    assert(!t.read(words[0]).support && !t.compare(1,2).na);
    t=reload(t);
    for(unsigned j=0;j<128;++j)
        for(unsigned i:{0,2,1,3,1,3}) {add(i,0); add(i,255);}
    t=reload(t);
    auto same=t.compare(1,2), different=t.compare(1,3);
    assert(same.measured && same.equal && same.na==256 && same.nb==512);
    assert(different.measured && !different.equal && different.witness==0);
    assert(different.a==128 && !different.b && different.na==256 && different.nb==256);
    assert(!t.compare(1,0).measured && !t.compare(0,0).equal);

    // Neither of these two sources appeared in either training phase.
    const Bytes copy{10,3,80,81}, flip{11,3,80,81};
    assert(t.role(copy)==t.role(words[0]) && t.role(flip)==t.role(words[2]));
    const auto before=dump(t);
    for(unsigned first:{0,255}) {
        auto a=t.read(copy,first), b=t.read(flip,first);
        assert(a.law[0]==b.law[0] && a.law[1]==b.law[1]);
        for(auto p:{&a,&b}) {
            unsigned target=p==&a?first:255-first;
            assert(p->quarters && p->support==384);
            for(const auto& q:p->law) {
                assert(*std::min_element(q.begin(),q.end())>0);
                assert(std::accumulate(q.begin(),q.end(),uint64_t(0))==UNIT);
            }
            assert(p->law[3][target]>p->law[0][target]);
            assert(p->law[3][target]>UNIT/2);
            assert(Model::integrate(uniform(),*p)[target]>UNIT/256);
            assert(Model::integrate(p->law[3],*p)==p->law[3]);
            const auto adjusted=Model::adjust(uniform(),*p);
            assert(std::accumulate(adjusted.begin(),adjusted.end(),uint64_t(0))==UNIT);
            assert(*std::min_element(adjusted.begin(),adjusted.end())>0);
            assert(adjusted[target]>UNIT/256);
            assert(Model::adjust(p->law[3],*p)==p->law[3]);
            assert(Model::adjust(uniform(),*p,0)==uniform());
        }
    }
    assert(dump(t)==before);
    for(unsigned j=0;j<3;++j) t.add(copy,5,0,0);
    auto sparse=t.compare(1,5);
    assert(sparse.nb==3 && !sparse.measured && !sparse.equal);
}

static std::string dump(const Model& m,bool transfer=true) {
    std::ostringstream out;
    m.save(out,false,true,true,transfer);
    return out.str();
}
static Model restore(const std::string& file) {
    std::istringstream in(file);
    return Model::load(in);
}
static void pending() {
    Model m;
    // On this sparse prefix, the first source closes after three bytes.
    const Bytes source{9,8,7};
    for(auto x:source) m.learn(x);
    assert(m.state().events[0].age==0 && Transfer::spelling(m.state(),0)==source);
    m.learn(0);
    assert(m.state().events[0].age==1 && !m.modelRoles(0).observations());
    auto file=dump(m), old=dump(m,false);
    assert(file.substr(0,8)=="CSWORLD5" && old.substr(0,8)=="CSWORLD4");
    auto resumed=restore(file), legacy=restore(old);
    assert(dump(resumed)==file && dump(legacy)==old && !legacy.roleBytes());
    assert(!legacy.activeLevel(legacy.state()) && legacy.predict(legacy.state())==legacy.forecast());
    assert(Transfer::spelling(resumed.state(),0)==source);
    auto branch=resumed.state();
    resumed.advance(branch,255);
    assert(dump(resumed)==file);
    m.learn(255); resumed.learn(255); legacy.learn(255);
    Transfer expected;
    expected.add(source,1,0,255);
    assert(dump(m.modelRoles(0))==dump(expected));
    assert(dump(resumed)==dump(m) && dump(legacy,false)==dump(m,false));
    assert(legacy.roleBytes()==1 && dump(restore(dump(legacy)))==dump(legacy));

    auto reset=restore(file);
    reset.boundary();
    reset.learn(255);
    assert(!reset.modelRoles(0).observations());
    m.boundary();
    m.learn(1);
    assert(dump(m.modelRoles(0))==dump(expected));
    for(auto bad:{file.substr(0,file.size()-5),file+"!"}) {
        bool failed=false;
        try {restore(bad);} catch(const std::exception&) {failed=true;}
        assert(failed);
    }
}

int main(int argc,char** argv) {
    if(argc==3) {
        const auto m=Model::open(argv[1]);
        std::ifstream in(argv[2],std::ios::binary);
        std::ostringstream original;
        original<<in.rdbuf();
        if(!in || !m.roleBytes() || dump(m,false)!=original.str()) return 1;
        auto s=m.start();
        unsigned used=0;
        for(unsigned j=0;j<512;++j) {
            unsigned l=m.activeLevel(s);
            auto before=m.forecast(s), after=m.predict(s);
            if(!l) assert(before==after);
            else {
                ++used;
                assert(s.events[l-1].id && s.events[l-1].age<=1);
                if(*std::max_element(before.begin(),before.end())>=UNIT/2) assert(after==before);
                if(!s.events[l-1].age) {
                    auto next=s;
                    m.advance(next,uint8_t(j));
                    assert(m.activeLevel(next)==l);
                    assert(m.activeRead(next).law==m.transfer(s,l-1,uint8_t(j)).law);
                }
            }
            m.advance(s,uint8_t(j));
        }
        assert(used);
        std::cout<<"CSWORLD4 recovered byte for byte\n";
        return 0;
    }
    if(argc!=1) return 1;
    joint();
    pending();
    std::cout<<"transfer checks passed\n";
}
