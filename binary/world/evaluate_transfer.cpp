// Every event closure asks for the next two raw bytes. Commit the first
// forecast before reading either byte and the conditional second forecast
// after reading only the first. Score complete pairs only. Overlapping
// and simultaneous closures each count as an origin. The separate stream
// score uses only the highest active level, exactly once per test byte.
#include "world.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <set>
#include <string_view>
#include <utility>

namespace {
using namespace world;
constexpr unsigned levels=3;
enum Method {
    SUFFIX, SHAPE, RANDOM, ROLE, ORIGINAL, SUFFIX_MIX, ROLE_MIX,
    PROTECTED, PROTECTED_SUFFIX, ADJUST, ADJUST_SHAPE, ADJUST_RANDOM, METHODS
};
constexpr const char* methods[]={
    "suffix","shape","random","role","original","suffix_mix","role_mix",
    "protected","protected_suffix","adjust","adjust_shape","adjust_random"
};
constexpr Method policies[]={ORIGINAL,PROTECTED,PROTECTED_SUFFIX,ADJUST,ADJUST_SHAPE,ADJUST_RANDOM};
enum Scope {
    ALL, NOVEL, FIRST, TEXT, RIG, CHESS, IMAGE, NAV, META, SCOPES
};
constexpr const char* scopes[]={
    "all","novel","novel_first","novel_text","novel_rig","novel_chess",
    "novel_image","novel_nav","novel_metadata"
};
static_assert(std::size(methods)==METHODS && std::size(scopes)==SCOPES);
using Read=decltype(std::declval<const Model&>().transfer(std::declval<const State&>(),0,absent));

// All possible event spellings fit inside the history ring. Sorting the
// first ring-size bytes of each suffix therefore suffices. Compare binary
// strings exactly, including NULs and strings crossing a file or record seam.
class Training {
    std::string bytes;
    std::vector<size_t> suffixes;
    static constexpr size_t width=std::tuple_size<decltype(State::ring)>::value;
    std::string_view prefix(size_t i) const {
        return std::string_view(bytes).substr(i,width);
    }
public:
    Training(const char* path,const Model& model) {
        std::ifstream in(path,std::ios::binary);
        if(!in) throw std::runtime_error("cannot open full training input");
        in.exceptions(std::ios::badbit);
        bytes.assign(std::istreambuf_iterator<char>(in),{});
        if(bytes.size()!=model.observations())
            throw std::runtime_error("full training length differs from checkpoint");
        const auto& s=model.state();
        for(unsigned j=0;j<width && j<s.n;++j)
            if(uint8_t(bytes[bytes.size()-1-j])!=s.lag(j))
                throw std::runtime_error("full training tail differs from checkpoint");
        suffixes.resize(bytes.size());
        std::iota(suffixes.begin(),suffixes.end(),size_t(0));
        std::sort(suffixes.begin(),suffixes.end(),
                  [&](size_t i,size_t j){return prefix(i)<prefix(j);});
    }
    bool contains(std::string_view spelling) const {
        if(spelling.empty() || spelling.size()>width) throw std::logic_error("invalid spelling");
        auto it=std::lower_bound(suffixes.begin(),suffixes.end(),spelling,
            [&](size_t i,std::string_view key){return prefix(i)<key;});
        return it!=suffixes.end() && prefix(*it).substr(0,spelling.size())==spelling;
    }
};

// Cumulative integer rounding of an equal-weight mixture. Inputs already
// give every byte at least one unit, so the mean retains positive support.
Dist average(const Dist& a,const Dist& b) {
    Dist out{};
    uint32_t rem=0;
    for(unsigned i=0;i<out.size();++i) {
        uint32_t v=a[i]+b[i]+rem;
        out[i]=v/2;
        rem=v%2;
    }
    return out;
}

struct Point {
    bool hit=false;
    uint32_t bits=0;
};
using Points=std::array<Point,METHODS>;
Point measureByte(const Dist& p,uint8_t target) {
    if(std::accumulate(p.begin(),p.end(),uint64_t(0))!=UNIT ||
       *std::min_element(p.begin(),p.end())==0) throw std::logic_error("invalid forecast");
    return {std::max_element(p.begin(),p.end())==p.begin()+target,
            log2q(UNIT)-log2q(p[target])};
}
Points measure(const Model& m,const Read& read,const Dist& original,uint8_t target) {
    Points points;
    auto record=[&](unsigned j,const Dist& p) {
        points[j]=measureByte(p,target);
    };
    for(unsigned j=SUFFIX;j<=ROLE;++j) record(j,read.law[j]);
    record(ORIGINAL,original);
    record(SUFFIX_MIX,average(read.law[SUFFIX],original));
    record(ROLE_MIX,average(read.law[ROLE],original));
    record(PROTECTED,m.integrate(original,read));
    record(PROTECTED_SUFFIX,m.integrate(original,read,0));
    record(ADJUST,m.adjust(original,read));
    record(ADJUST_SHAPE,m.adjust(original,read,1));
    record(ADJUST_RANDOM,m.adjust(original,read,2));
    return points;
}

unsigned baseline(unsigned method) {
    return method>=PROTECTED ? ORIGINAL : SUFFIX;
}
struct StreamScore {
    uint64_t bytes=0, hits=0, bits=0, lost=0, gained=0;
    void add(Point answer,Point original) {
        if(bytes==UINT64_MAX || UINT64_MAX-bits<answer.bits)
            throw std::overflow_error("stream score overflow");
        ++bytes;
        hits+=answer.hit;
        bits+=answer.bits;
        lost+=original.hit && !answer.hit;
        gained+=!original.hit && answer.hit;
    }
    void report(Method method) const {
        std::cout<<"scope=stream level=active method="<<methods[method]<<" reference=original"
                 <<" bytes="<<bytes<<" top1="<<hits<<" bits_q16="<<bits
                 <<" bits_per_byte_q16="<<bits/bytes<<" kept="<<hits-gained
                 <<" lost="<<lost<<" gained="<<gained<<'\n';
    }
};
struct Score {
    uint64_t count=0, hit1=0, hit2=0, bits1=0, bits2=0, lost=0, gained=0;
    void add(unsigned method,const Points& a,const Points& b) {
        const auto& first=a[method];
        const auto& second=b[method];
        if(count==UINT64_MAX/2 || UINT64_MAX-bits1-bits2<uint64_t(first.bits)+second.bits)
            throw std::overflow_error("score overflow");
        ++count;
        hit1+=first.hit; hit2+=second.hit;
        bits1+=first.bits; bits2+=second.bits;
        auto ref=baseline(method);
        lost+=(a[ref].hit && !first.hit)+(b[ref].hit && !second.hit);
        gained+=(!a[ref].hit && first.hit)+(!b[ref].hit && second.hit);
    }
    void report(unsigned scope,unsigned level,unsigned method) const {
        if(!count) return;
        std::cout<<"scope="<<scopes[scope]<<" level="<<(level==levels?"all":std::to_string(level+1))
                 <<" method="<<methods[method]<<" reference="<<methods[baseline(method)]
                 <<" events="<<count<<" bytes="<<2*count<<" top1="<<hit1+hit2
                 <<" bits_q16="<<bits1+bits2<<" bits_per_byte_q16="<<(bits1+bits2)/(2*count)
                 <<" kept="<<hit1+hit2-gained<<" lost="<<lost<<" gained="<<gained
                 <<" first_top1="<<hit1<<" second_top1="<<hit2
                 <<" first_bits_q16="<<bits1<<" second_bits_q16="<<bits2<<'\n';
    }
};

struct Pending {
    std::optional<Read> second;
    Points first;
    bool novel=false, unique=false;
    Scope closing=ALL;
};
class Evaluation {
    const Model& model;
    std::istream& input;
    const Training& training;
    State state;
    Scope previous=ALL;
    std::array<Pending,levels> pending{};
    std::array<std::set<std::string>,levels> seen;
    std::array<std::array<std::array<Score,METHODS>,levels+1>,SCOPES> scores{};
    std::array<StreamScore,METHODS> stream{};

    void require(bool ok,const char* msg) const {
        if(!ok) throw std::runtime_error(std::string(msg)+" after "+std::to_string(state.n)+" bytes");
    }
    void mark(unsigned level) {
        unsigned n=state.events[level].span;
        require(n && n<=state.n && n<=state.ring.size(),"invalid closure span");
        std::string spelling(n,'\0');
        for(unsigned j=0;j<n;++j) spelling[j]=char(state.lag(n-1-j));
        auto& pair=pending[level];
        pair.closing=previous;
        pair.novel=!training.contains(spelling);
        // Count the first closure of this novel full spelling at this
        // level. Occurrences in other levels have independent status.
        pair.unique=pair.novel && seen[level].insert(std::move(spelling)).second;
    }
    void finish(unsigned level,const Points& second) {
        auto& pair=pending[level];
        auto add=[&](Scope scope) {
            for(unsigned m=0;m<METHODS;++m) {
                scores[scope][level][m].add(m,pair.first,second);
                scores[scope][levels][m].add(m,pair.first,second);
            }
        };
        add(ALL);
        if(pair.novel) {
            add(NOVEL);
            if(pair.unique) add(FIRST);
            if(pair.closing!=ALL) add(pair.closing);
        }
        pair.second.reset();
    }
    uint8_t step(Scope group) {
        // A single frozen one-byte forecast serves every active origin
        // and the uninterrupted stream (including metadata and EOF tails).
        // Each conditional transfer read was fixed at the preceding step,
        // while state still described its exact originating closure.
        std::array<std::optional<Read>,levels> next;
        const auto selected=model.activeLevel(state);
        const auto original=model.forecast(state);
        for(unsigned l=0;l<levels;++l)
            if(state.n && !state.events[l].age) next[l]=model.transfer(state,l,absent);
        char c;
        require(bool(input.get(c)),"truncated record");
        auto b=uint8_t(c);
        // Reuse the paired read selected by the live policy. At age one,
        // the previous closure spelling and first byte are still identical.
        Points chosen;
        bool captured=!selected;
        if(!selected) chosen.fill(measureByte(original,b));
        for(unsigned l=0;l<levels;++l) {
            auto& pair=pending[l];
            if(pair.second) {
                auto second=measure(model,*pair.second,original,b);
                if(selected==l+1 && state.events[l].age==1) {
                    chosen=second;
                    captured=true;
                }
                finish(l,second);
            }
            if(next[l]) {
                mark(l);
                pair.first=measure(model,*next[l],original,b);
                if(selected==l+1) {
                    chosen=pair.first;
                    captured=true;
                }
                pair.second=model.transfer(state,l,b);
            }
        }
        require(captured,"missing active transfer read");
        for(auto m:policies) stream[m].add(chosen[m],chosen[ORIGINAL]);
        model.advance(state,b);
        previous=group;
        return b;
    }
    void take(Scope scope,unsigned n) {
        for(unsigned j=0;j<n;++j) step(scope);
    }
public:
    Evaluation(const Model& m,std::istream& in,const Training& data):
        model(m), input(in), training(data), state(m.start()) {}
    void run(bool mixed) {
        bool rig=false,chess=false,nav=false;
        while(input.peek()!=std::char_traits<char>::eof()) {
            if(!mixed) { step(ALL); continue; }
            // These tags classify the closing byte only. State never
            // resets and the model never receives a group ID.
            switch(step(META)) {
            case 'P': rig=true; take(RIG,28); break;
            case 'p':
                require(rig && step(META)<=4,"invalid rig command");
                take(RIG,28); break;
            case 'C': chess=true; take(CHESS,68); break;
            case 'c': {
                auto from=step(META), to=step(META), promotion=step(META);
                require(chess && from<64 && to<64 && from!=to && promotion!=1 && promotion<=5,
                        "invalid chess move");
                take(CHESS,68); break;
            }
            case 'T': {
                auto n=step(META);
                require(n && n<=128,"invalid text length");
                take(TEXT,n); break;
            }
            case 'I': step(META); take(IMAGE,1024); break;
            case 'N': nav=true; break;
            case 'n':
                require(nav,"navigation shot before reset");
                take(META,4); take(NAV,40); take(META,18); break;
            default: require(false,"unknown record tag");
            }
        }
        require(input.eof() && !input.bad(),"read failure");
        require(state.n>0,"empty test stream");
        std::cout<<"stream_bytes="<<state.n<<" training_bytes="<<model.observations()<<'\n';
        for(auto m:policies) {
            require(stream[m].bytes==state.n,"incorrect stream byte count");
            stream[m].report(m);
        }
        for(unsigned g=0;g<SCOPES;++g) for(unsigned l=0;l<=levels;++l)
            for(unsigned m=0;m<METHODS;++m) scores[g][l][m].report(g,l,m);
    }
};
} // namespace

int main(int argc,char** argv) try {
    bool mixed=argc==5 && std::string(argv[4])=="mixed";
    if(argc!=4 && !mixed) throw std::invalid_argument("usage: evaluate_transfer MODEL TEST FULLTRAIN [mixed]");
    std::ifstream input(argv[2],std::ios::binary);
    if(!input) throw std::runtime_error("cannot open evaluation input");
    input.exceptions(std::ios::badbit);
    if(std::filesystem::equivalent(argv[2],argv[3]))
        throw std::invalid_argument("training and evaluation inputs must be separate");
    const auto model=world::Model::open(argv[1]);
    for(unsigned i=0;i<levels;++i)
        if(model.modelRoles(i).observations()<=RoleTree::sample)
            throw std::invalid_argument("need fitted event roles at all three levels");
    const Training training(argv[3],model);
    Evaluation(model,input,training).run(mixed);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
