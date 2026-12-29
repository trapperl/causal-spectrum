#include "command.h"
#include <cassert>
#include <numeric>
#include <random>

using namespace world;
static std::string dump(const Model& m,bool events=true) {
    std::ostringstream stream;
    m.save(stream,false,true,events);
    return stream.str();
}
static Model openBytes(const std::string& bytes) {
    std::istringstream in(bytes);
    return Model::load(in);
}

static void compare(const Model& a,const Model& b) {
    assert(a.forecast()==b.forecast());
    assert(a.ahead(a.state())==b.ahead(b.state()));
    for(int mode=0;mode<=3;++mode) {
        auto p=a.far(a.state(),mode);
        assert(p==b.far(b.state(),mode));
        for(auto& r:p) {
            assert(*std::min_element(r.begin(),r.end())>0);
            assert(std::accumulate(r.begin(),r.end(),uint64_t(0))==UNIT);
        }
    }
    assert(a.eventsText(a.state())==b.eventsText(b.state()));
    assert(dump(a)==dump(b));
}
static void training() {
    Model m;
    std::mt19937_64 rng(730);
    for(int i=0;i<700;++i) m.learn(uint8_t((i%23<15)?i%6:rng()%41));
    auto file=dump(m);
    assert(file.substr(0,8)=="CSWORLD5");
    auto old=dump(m,false);
    assert(old.substr(0,8)=="CSWORLD3");
    auto earlier=openBytes(old);
    assert(!earlier.eventBytes() && dump(earlier)==old);
    auto n=openBytes(file);
    compare(m,n);
    for(unsigned i=0;i<700;++i) {
        uint8_t x=uint8_t(rng()%5);
        if(i==101) {m.boundary(); n.boundary(); earlier.boundary();}
        auto before=m.forecast();
        assert(m.learn(x)==before[x] && n.learn(x)==before[x] && earlier.learn(x)==before[x]);
        if(i==19 || i==103 || i==142 || i==165) {
            n=openBytes(dump(n)); compare(m,n);
        }
    }
    compare(m,n);
    assert(dump(m,false)==dump(earlier,false));
    for(auto bad:{file.substr(0,file.size()-30),file+"x"}) {
        bool failed=false;
        try { openBytes(bad); } catch(const std::exception&) { failed=true; }
        assert(failed);
    }
}
static void nested() {
    Model m;
    std::mt19937_64 rng(34);
    Bytes bytes;
    for(int i=0;i<3000;++i) {
        auto b=uint8_t(i%64<32?10+i%4:50+rng()%4);
        bytes.push_back(b);
        m.learn(b);
    }
    const auto before=dump(m);
    auto s=m.start();
    std::array<uint64_t,3> prior{}, starts{};
    unsigned whole=0, shortGroups=0, longGroups=0;
    for(auto b:bytes) {
        m.advance(s,b);
        ++starts[0];
        for(unsigned i=0;i<3;++i) {
            auto& e=s.events[i];
            if(e.age) { assert(e.age==s.n-prior[i]); continue; }
            assert(i==0 || s.events[i-1].age==0);
            assert(e.id && e.span==s.n-prior[i] && e.children==starts[i]);
            assert(e.children>=2 && e.children<=6);
            if(!i) { shortGroups+=e.span==2; longGroups+=e.span>2; }
            if(e.word) {
                auto& w=m.eventWord(i,e.word);
                assert(w.size()==e.span);
                for(unsigned j=0;j<e.span;++j) assert(w[j]==s.lag(e.span-1-j));
                ++whole;
            }
            if(i<2) ++starts[i+1];
            prior[i]=s.n;
            starts[i]=0;
        }
    }
    assert(whole && shortGroups && longGroups && prior[2]);
    auto branch=s;
    for(int j=0;j<100;++j) m.advance(branch,uint8_t(j));
    const auto first=m.far(s);
    const auto greedy=m.greedyFar(s);
    const auto mixed=Model::blend(first,greedy);
    assert(Model::blend(first,first)==first);
    assert(Model::blend(greedy,first)==mixed);
    for(unsigned j=0;j<3;++j) {
        assert(std::accumulate(mixed[j].begin(),mixed[j].end(),uint64_t(0))==UNIT);
        for(unsigned b=0;b<256;++b)
            assert(2*mixed[j][b]>=std::max(first[j][b],greedy[j][b]));
    }
    assert(m.far(s)==first && dump(m)==before);
    assert(cli::aimLine(m,s,"00","32",{{1},{1}},true).find("winner=tie ")==0);
}
static void disjoint() {
    Model m;
    for(int i=0;i<10;++i) {
        m.boundary();
        for(int j=0;j<20;++j) m.learn(uint8_t(i));
    }
    // Many short episodes produce no 64-byte training target.
    auto q=m.far(m.state(),1);
    assert(q[0]==q[1] && q[1]==q[2]);
    compare(m,openBytes(dump(m)));
    m.boundary();
    assert(!m.state().events[0].id);
    compare(m,openBytes(dump(m)));
}
static void assembled() {
    Model m;
    for(int i=0;i<400;++i) m.learn(0x63);
    auto before=dump(m);
    auto s=m.continued(m.start(),{1,2,3,4,5});
    for(unsigned l=0;l<3;++l) {
        auto words=m.composeEvents(s,l);
        auto branch=s;
        for(unsigned i=1,j=0;i<=4;++i) {
            do {
                auto q=m.forecast(branch);
                m.advance(branch,uint8_t(std::max_element(q.begin(),q.end())-q.begin()));
            } while(branch.events[l].age);
            if(i!=(1u<<j)) continue;
            auto& word=words[j++];
            assert(word.size()==branch.events[l].span);
            for(unsigned k=0;k<word.size();++k)
                assert(word[k]==branch.lag(unsigned(word.size())-1-k));
        }
    }
    assert(s.n==5 && dump(m)==before);
}
int main(int argc,char** argv) {
    if(argc==3) {
        const auto m=Model::open(argv[1]);
        std::ifstream in(argv[2],std::ios::binary);
        std::ostringstream original;
        original<<in.rdbuf();
        if(!in || !m.eventBytes() || dump(m,false)!=original.str()) return 1;
        std::cout<<"CSWORLD3 recovered byte for byte\n";
        return 0;
    }
    if(argc!=1) return 1;
    training(); nested(); disjoint(); assembled();
    std::cout<<"event checks passed\n";
}
