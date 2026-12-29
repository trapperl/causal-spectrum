#include "command.h"
#include <cassert>
#include <numeric>
#include <random>
#include <sstream>
using namespace world;

static std::string dump(const Model& m,bool include=true) {
    std::ostringstream out;
    m.save(out,false,include);
    return out.str();
}
static Model restore(const std::string& bytes) {
    std::istringstream in(bytes);
    return Model::load(in);
}
static void check(const Model& m,const State& s) {
    const auto read=m.ahead(s);
    assert(read[0]==m.forecast(s));
    for(auto& p:read) {
        assert(*std::min_element(p.begin(),p.end())>0);
        assert(std::accumulate(p.begin(),p.end(),uint64_t(0))==UNIT);
    }
}
static void windows() {
    Model m;
    assert(!m.aheadBlocks());
    for(int i=0;i<8;++i) {
        m.learn(uint8_t(i));
        assert(!m.aheadBlocks());
        auto saved=dump(m);
        m=restore(saved);
        assert(dump(m)==saved);
    }
    m.learn(255);
    assert(m.aheadBlocks()==1);
    m.boundary();
    for(int i=0;i<8;++i) m.learn(0);
    assert(m.aheadBlocks()==1);
    m.learn(8);
    assert(m.aheadBlocks()==2);
    auto v2=dump(m,false);
    assert(v2.substr(0,8)=="CSWORLD2");
    auto old=restore(v2);
    assert(dump(old)==v2 && !old.aheadBlocks());
    assert(old.forecast()==m.forecast());
    for(int i=0;i<8;++i) old.learn(8);
    assert(old.aheadBlocks()==1);
    auto snapshot=dump(m);
    assert(snapshot.substr(0,8)=="CSWORLD3");
    for(auto data:{snapshot.substr(0,snapshot.size()-15),snapshot+"x"}) {
        bool rejected=false;
        try { restore(data); } catch(const std::runtime_error&) { rejected=true; }
        assert(rejected);
    }
}
static void distant() {
    // An action determines byte eight, with seven uninformative bytes
    // between the decision and the outcome.
    Model m;
    std::mt19937 rng(411);
    for(int i=0;i<500;++i) {
        m.learn(201);
        m.learn(uint8_t(202+i%2));
        for(int j=0;j<7;++j) m.learn(uint8_t(rng()%180));
        m.learn(i%2?0:255);
    }
    auto bytes=dump(m);
    auto n=restore(bytes);
    auto s=m.continued(m.start(),{13,119,74,201});
    for(int action=0;action<2;++action) {
        auto v=m.continued(s,{uint8_t(202+action)});
        check(m,v);
        auto p=m.ahead(v);
        assert(p==n.ahead(v));
        assert(p.back()[action?0:255]>UNIT/2);
        auto result=block(m,v);
        auto path=v,greedy=v;
        ctx::Mass actual=1,base=1;
        assert(result.bytes.size()==8);
        for(auto b:result.bytes) {
            auto q=m.forecast(greedy);
            auto mx=std::max_element(q.begin(),q.end());
            base=query_detail::times(base,*mx);
            actual=query_detail::times(actual,m.forecast(path)[b]);
            m.advance(greedy,uint8_t(mx-q.begin())); m.advance(path,b);
        }
        assert(result.numerator==actual && !(actual<base));
    }
    auto answer=cli::aimLine(m,s,"ff","8",{{202},{203}});
    assert(answer.find("winner=ca ")==0);
    assert(cli::aimLine(m,s,"00","8",{{203},{203}}).find("winner=tie ")==0);
    for(auto bad:{"0","9","-1"}) {
        bool rejected=false;
        try {cli::aimLine(m,s,"00",bad,{{202},{203}});} catch(const std::invalid_argument&) {rejected=true;}
        assert(rejected);
    }
    assert(dump(m)==bytes);
    // Cross fresh partial batches, a phrase growth and ring wrap.
    for(int i=0;i<410;++i) {
        auto x=uint8_t(rng()%7);
        assert(n.learn(x)==m.learn(x));
    }
    assert(dump(n)==dump(m));
}
static void shifts() {
    // Force the first dynamics refresh and a checkpoint in its middle.
    Model m;
    for(int i=0;i<2290;++i) {
        m.learn(29);
        if(i==2250) {
            auto saved=dump(m); m=restore(saved);
            assert(dump(m)==saved);
        }
    }
    check(m,m.state());
    auto saved=dump(m);
    auto n=restore(saved);
    assert(n.ahead(n.state())==m.ahead(m.state()));
    assert(saved==dump(n));
}
static void horizonEdits() {
    Edits e;
    State s;
    // Learn a stable 12-byte region. At slot 2, future slot 9 can
    // reference the previous record, with no filler for slots 2 to 8.
    for(int r=0;r<64;++r) for(int j=0;j<12;++j) {
        auto b=uint8_t(70+j);
        if(j) e.learn(s,{70,12,unsigned(j)},b);
        s.accept(b,0);
    }
    s.accept(70,0); s.accept(71,0);
    auto fx=e.forecast(s,{70,12,2},7);
    assert(fx.n>=8 && fx.hits>fx.n/2 && fx.value==79);
    assert(!e.forecast(s,{70,12,2},10).n);
}
int main(int argc,char** argv) {
    if(argc==3) {
        const auto m=Model::open(argv[1]);
        std::ifstream original(argv[2],std::ios::binary);
        std::ostringstream bytes;
        bytes<<original.rdbuf();
        if(!original || !m.aheadBlocks() || dump(m,false)!=bytes.str()) {
            std::cerr<<"checkpoint mismatch\n";
            return 1;
        }
        std::cout<<"earlier checkpoint matches byte for byte\n";
        return 0;
    }
    if(argc!=1) return 1;
    windows(); distant(); shifts(); horizonEdits();
    std::cout<<"multi-byte checks passed\n";
}
