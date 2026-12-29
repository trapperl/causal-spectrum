// Paired, frozen forecasts on a continuous input. Anchors are prefix lengths
// 128, 145, ... at stride 17 to vary phase against common record sizes.
// Group labels describe targets only. Overlapping forecasts are paired.
#include "world.h"
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>

namespace {
using namespace world;
constexpr unsigned warm=128, stride=17;
constexpr std::array<unsigned,3> horizons{16,32,64};
constexpr unsigned H=horizons.size();
constexpr unsigned slots=(horizons.back()+stride-1)/stride;
enum Group { ALL, PAYLOAD, META, TEXT, RIG, CHESS, IMAGE, NAV, GROUPS };
enum Method { HIERARCHY, FLAT, NO_SHARING, SINGLE, GREEDY, REPEAT, BLEND, FLAT_BLEND, FIXED, METHODS };
constexpr const char* groups[]={"all","payload","metadata","text","rig","chess","image","nav"};
constexpr const char* methods[]={"hierarchy","flat","no_sharing","single","greedy","repeat","blend","flat_blend","fixed"};
static_assert(sizeof(groups)/sizeof(*groups)==GROUPS && sizeof(methods)/sizeof(*methods)==METHODS);
using Future=std::array<Dist,H>;
using Forecasts=std::array<Future,METHODS>;

unsigned top(const Dist& p) {
    return unsigned(std::max_element(p.begin(),p.end())-p.begin());
}

// Rebuild just the control's event evidence, with exactly three children
// per level. Replay dictionary growth in order so training never consults
// a phrase learned later. Neither stored Model receives any updates.
void fitFixed(Events& extra,const Model& model,const char* initial,const char* train) {
    std::ifstream input(train,std::ios::binary);
    if(!input) throw std::runtime_error("cannot open fixed training input");
    input.exceptions(std::ios::badbit);
    State s;
    Parts parts;
    {
        const auto base=Model::open(initial);
        if(base.eventBytes() || base.observations()+model.eventBytes()!=model.observations())
            throw std::invalid_argument("expected the checkpoint before event training");
        s=base.state();
        parts=base.dictionary();
    }
    char c;
    while(input.get(c)) {
        if(extra.bytes()>=model.eventBytes()) throw std::runtime_error("extra fixed training bytes");
        auto b=uint8_t(c);
        s.accept(b,parts.learn(s.part,b));
        extra.learn(s,parts,true);
    }
    if(!input.eof() || extra.bytes()!=model.eventBytes())
        throw std::runtime_error("incomplete fixed training input");
    std::ostringstream rebuilt,expected;
    parts.save(rebuilt);
    model.dictionary().save(expected);
    if(!rebuilt || !expected || rebuilt.str()!=expected.str())
        throw std::runtime_error("replayed dictionary differs from checkpoint");
}

struct Score {
    uint64_t bytes=0,hits=0,bits=0,lost=0,gained=0;
    void add(bool hit,bool flatHit,uint32_t loss) {
        if(bytes==UINT64_MAX || bits>UINT64_MAX-loss)
            throw std::overflow_error("score overflow");
        ++bytes;
        hits+=hit;
        bits+=loss;
        lost+=flatHit && !hit;
        gained+=!flatHit && hit;
    }
    void report(unsigned group,unsigned method,unsigned k) const {
        if(!bytes) return;
        std::cout<<"group="<<groups[group]<<" method="<<methods[method]
                 <<" h="<<(k==H?"all":std::to_string(horizons[k]))
                 <<" bytes="<<bytes<<" top1="<<hits
                 <<" bits_q16="<<bits<<" bits_per_byte_q16="<<bits/bytes
                 <<" kept="<<hits-gained<<" lost="<<lost<<" gained="<<gained<<'\n';
    }
};

class Evaluation {
    const Model& model;
    std::istream& in;
    State state;
    const Events* fixed;
    State fixedState;
    const unsigned methodCount;
    std::array<Forecasts,slots> pending{};
    std::array<std::array<std::array<Score,H+1>,METHODS>,GROUPS> scores{};

    void require(bool ok,const char* msg) const {
        if(!ok) throw std::runtime_error(std::string(msg)+" after "+std::to_string(state.n)+" bytes");
    }
    void commit() {
        auto& f=pending[((state.n-warm)/stride)%slots];
        for(int mode=HIERARCHY;mode<=SINGLE;++mode) f[mode]=model.far(state,mode);
        if(fixed) f[FIXED]=fixed->forecast(fixedState,model.dictionary(),0);
        Dist repeat{};
        repeat.fill(1); // give all other bytes the minimum mass
        repeat[state.lag(0)]=UNIT-255;
        f[REPEAT].fill(repeat);
        f[GREEDY]=model.greedyFar(state);
        f[BLEND]=Model::blend(f[HIERARCHY],f[GREEDY]);
        f[FLAT_BLEND]=Model::blend(f[FLAT],f[GREEDY]);
        for(unsigned m=0;m<methodCount;++m) for(auto& p:f[m]) {
            require(std::accumulate(p.begin(),p.end(),uint64_t(0))==UNIT &&
                    *std::min_element(p.begin(),p.end())>0,"invalid law");
        }
    }
    void score(Group group,uint8_t b) {
        // The byte in hand has 1-based index t. Each forecast retires
        // before its circular slot is reused 68 bytes after its origin.
        const auto t=state.n+1;
        for(unsigned k=0;k<H;++k) {
            if(t<warm+horizons[k]) break;
            auto offset=t-warm-horizons[k];
            if(offset%stride!=0) continue;
            const auto& f=pending[(offset/stride)%slots];
            bool flatHit=top(f[FLAT][k])==b;
            for(unsigned m=0;m<methodCount;++m) {
                auto& p=f[m][k];
                bool hit=top(p)==b;
                uint32_t loss=log2q(UNIT)-log2q(p[b]);
                auto add=[&](Group g) {
                    scores[g][m][k].add(hit,flatHit,loss);
                    scores[g][m][H].add(hit,flatHit,loss);
                };
                add(ALL);
                if(group!=ALL) add(group);
                if(group!=ALL && group!=META) add(PAYLOAD);
            }
        }
    }
    uint8_t step(Group group) {
        if(state.n>=warm && (state.n-warm)%stride==0) commit();
        char c;
        require(bool(in.get(c)),"truncated record");
        score(group,uint8_t(c));
        if(fixed) {
            auto b=uint8_t(c);
            const auto& parts=model.dictionary();
            fixedState.accept(b,parts.follow(fixedState.part,b));
            fixed->advance(fixedState,parts,true);
        }
        model.advance(state,uint8_t(c));
        return uint8_t(c);
    }
    void take(Group group,unsigned count) {
        for(unsigned j=0;j<count;++j) step(group);
    }
public:
    Evaluation(const Model& m,std::istream& input,const Events* control):
        model(m),in(input),state(m.start()),fixed(control),fixedState(state),methodCount(control?METHODS:FIXED) {}
    void run(bool mixed) {
        bool rig=false,chess=false,nav=false;
        while(in.peek()!=std::char_traits<char>::eof()) {
            if(!mixed) { step(ALL); continue; }
            switch(step(META)) {
            case 'P': rig=true; take(RIG,28); break;
            case 'p':
                require(rig && step(META)<=4,"invalid rig command");
                take(RIG,28);
                break;
            case 'C': chess=true; take(CHESS,68); break;
            case 'c': {
                auto from=step(META),to=step(META),promotion=step(META);
                require(chess && from<64 && to<64 && from!=to && promotion!=1 && promotion<=5,
                        "invalid chess move");
                take(CHESS,68);
                break;
            }
            case 'T': {
                auto n=step(META);
                require(n && n<=128,"invalid text length");
                take(TEXT,n);
                break;
            }
            case 'I': step(META); take(IMAGE,1024); break;
            case 'N': nav=true; break;
            case 'n':
                require(nav,"navigation shot before reset");
                take(META,4); take(NAV,40); take(META,18);
                break;
            default: require(false,"unknown record tag");
            }
        }
        require(in.eof() && !in.bad(),"read failure");
        require(scores[ALL][HIERARCHY][H].bytes>0,"no forecast reached a target");
        for(unsigned k=0;k<H;++k) {
            auto minimum=warm+horizons[k];
            auto expected=state.n<minimum?0:1+(state.n-minimum)/stride;
            for(unsigned m=0;m<methodCount;++m) require(scores[ALL][m][k].bytes==expected,"anchor count mismatch");
        }
        std::cout<<"stream_bytes="<<state.n<<" warm="<<warm<<" stride="<<stride
                 <<" reference=flat\n";
        for(unsigned g=0;g<GROUPS;++g) for(unsigned m=0;m<methodCount;++m)
            for(unsigned k=0;k<=H;++k) scores[g][m][k].report(g,m,k);
    }
};
} // namespace

int main(int argc,char** argv) try {
    bool fixed=argc>=6 && std::string(argv[argc-3])=="--fixed";
    int end=fixed?argc-3:argc;
    bool mixed=end==4 && std::string(argv[3])=="mixed";
    if(!(end==3 || (end==4 && (mixed || std::string(argv[3])=="raw"))))
        throw std::invalid_argument("usage: evaluate_events MODEL INPUT [raw|mixed] [--fixed WARM_MODEL TRAIN_BYTES]");
    std::ifstream input(argv[2],std::ios::binary);
    if(!input) throw std::runtime_error("cannot open evaluation input");
    input.exceptions(std::ios::badbit);
    const auto model=world::Model::open(argv[1]);
    if(!model.eventBytes()) throw std::invalid_argument("no event training yet");
    Events extra;
    if(fixed) {
        if(std::filesystem::equivalent(argv[2],argv[end+2]))
            throw std::invalid_argument("training and evaluation inputs must be separate");
        fitFixed(extra,model,argv[end+1],argv[end+2]);
    }
    Evaluation(model,input,fixed?&extra:nullptr).run(mixed);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
