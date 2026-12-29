// Frozen forecasts. Each real prefix produces eight predictions at once.
// Greedy forecasts condition on their own earlier choices. Neither predictor
// sees a byte from the chunk before committing all eight distributions.
#include "query.h"
#include <filesystem>
#include <iostream>
#include <numeric>

namespace {
using namespace world;
constexpr unsigned H=8;
using Future=std::array<Dist,H>;
enum Method { DIRECT, GREEDY, REPEAT, LAG, METHODS };
constexpr const char* methods[]={"direct","greedy","repeat","lag"};
enum Group { ALL, TEXT, RIG, CHESS, IMAGE, NAV, GROUPS };
constexpr const char* groups[]={"all","text","rig","chess","image","nav"};

uint8_t top(const Dist& p) {
    return uint8_t(std::max_element(p.begin(),p.end())-p.begin());
}

// Independent count baseline for (last visible byte, distance) -> outcome.
// Fit only from a caller-supplied training stream, never from scored bytes.
std::vector<Future> fitLag(const char* path) {
    std::ifstream input(path,std::ios::binary);
    if(!input) throw std::runtime_error("cannot open training stream");
    input.exceptions(std::ios::badbit);
    std::vector<std::array<Row,H>> counts(257);
    Row marginal;
    State history;
    char c;
    while(input.get(c)) {
        auto b=uint8_t(c);
        marginal.add(b);
        for(unsigned h=0;h<H && h<history.n;++h)
            counts[history.lag(h)][h].add(b);
        history.accept(b,0);
    }
    if(!input.eof() || history.n<=H) throw std::runtime_error("invalid or short training stream");
    std::vector<Future> laws(257);
    auto prior=marginal.law(uniform());
    for(unsigned x=0;x<=absent;++x) for(unsigned h=0;h<H;++h) {
        auto p=counts[x][h].law(prior);
        laws[x][h]=apportion(UNIT,[&](unsigned b){return p[b];},true);
    }
    return laws;
}

struct Score {
    uint64_t bytes=0,hits=0,bits=0,lost=0,gained=0;
    void add(bool hit,bool greedyHit,uint32_t loss) {
        if(bytes==UINT64_MAX || bits>UINT64_MAX-loss)
            throw std::overflow_error("score overflow");
        ++bytes;
        hits+=hit;
        bits+=loss;
        lost+=greedyHit && !hit;
        gained+=hit && !greedyHit;
    }
};
struct Results {
    std::array<Score,H> horizon{};
    Score later,whole;
    void report(unsigned group,unsigned method) const {
        if(!whole.bytes) return;
        std::cout<<"group="<<groups[group]<<" method="<<methods[method]
                 <<" chunks="<<whole.bytes<<" exact8="<<whole.hits
                 <<" lost8="<<whole.lost<<" gained8="<<whole.gained<<'\n';
        for(unsigned h=0;h<=H;++h) {
            auto& s=h==H?later:horizon[h];
            std::cout<<"group="<<groups[group]<<" method="<<methods[method]
                     <<" h="<<(h==H?"2-8":std::to_string(h+1))
                     <<" bytes="<<s.bytes<<" top1="<<s.hits<<" bits_q16="<<s.bits
                     <<" bits_per_byte_q16="<<s.bits/s.bytes
                     <<" lost="<<s.lost<<" gained="<<s.gained<<'\n';
        }
    }
};

class Evaluation {
    const Model& model;
    State state;
    std::istream& input;
    const std::vector<Future>& lag;
    std::array<std::array<Results,METHODS>,GROUPS> scores{};
    std::array<Score,GROUPS> ranked{};
    std::map<std::string,Score> selected;

    void require(bool ok,const char* reason) const {
        if(!ok) throw std::runtime_error(std::string(reason)+" at prefix "+std::to_string(state.n));
    }
    uint8_t visible() {
        char c;
        require(bool(input.get(c)),"truncated record");
        model.advance(state,uint8_t(c));
        return uint8_t(c);
    }
    void skip(unsigned n) { for(unsigned j=0;j<n;++j) visible(); }

    void chunk(Group group) {
        std::array<Future,METHODS> p;
        p[DIRECT]=model.ahead(state);
        auto branch=state;
        for(auto& dist:p[GREEDY]) {
            dist=model.forecast(branch);
            model.advance(branch,top(dist));
        }
        require(p[DIRECT][0]==p[GREEDY][0],"horizon one changed");
        auto choice=rankBlock(model,state,p[DIRECT],p[GREEDY]);
        Dist repeat=uniform();
        if(state.n) {
            repeat.fill(1);
            repeat[state.lag(0)]=UNIT-255;
        }
        p[REPEAT].fill(repeat);
        if(!lag.empty()) p[LAG]=lag[state.lag(0)];
        char data[H];
        input.read(data,H);
        if(input.gcount()!=H) {
            require(group==ALL && input.eof(),"truncated payload");
            for(int j=0;j<input.gcount();++j) model.advance(state,uint8_t(data[j]));
            return;
        }
        bool greedyExact=true;
        for(unsigned h=0;h<H;++h) greedyExact &= top(p[GREEDY][h])==uint8_t(data[h]);
        bool correct=std::equal(choice.bytes.begin(),choice.bytes.end(),data,
            [](uint8_t a,char b){return a==uint8_t(b);});
        ranked[ALL].add(correct,greedyExact,0);
        selected[choice.source].add(correct,greedyExact,0);
        if(group!=ALL) ranked[group].add(correct,greedyExact,0);
        for(unsigned m=0;m<(lag.empty()?LAG:METHODS);++m) {
            auto& detail=scores[group][m];
            auto& total=scores[ALL][m];
            bool exact=true;
            for(unsigned h=0;h<H;++h) {
                const auto& law=p[m][h];
                require(std::accumulate(law.begin(),law.end(),uint64_t(0))==UNIT &&
                        *std::min_element(law.begin(),law.end())>0,"invalid law");
                uint8_t b=uint8_t(data[h]);
                bool hit=top(law)==b, greedyHit=top(p[GREEDY][h])==b;
                exact &= hit;
                auto loss=log2q(UNIT)-log2q(law[b]);
                auto add=[&](Results& r){
                    r.horizon[h].add(hit,greedyHit,loss);
                    if(h) r.later.add(hit,greedyHit,loss);
                };
                add(total);
                if(group!=ALL) add(detail);
            }
            total.whole.add(exact,greedyExact,0);
            if(group!=ALL) detail.whole.add(exact,greedyExact,0);
        }
        for(char b:data) model.advance(state,uint8_t(b));
    }
    void payload(Group group,unsigned n) {
        for(unsigned j=0;j<n/H;++j) chunk(group);
        skip(n%H);
    }
public:
    Evaluation(const Model& m,std::istream& in,const std::vector<Future>& controls)
        : model(m),state(m.start()),input(in),lag(controls) {}
    void run(bool mixed) {
        bool rig=false,chess=false,nav=false;
        while(input.peek()!=std::char_traits<char>::eof()) {
            if(!mixed) { chunk(ALL); continue; }
            switch(visible()) {
            case 'P': rig=true; payload(RIG,28); break;
            case 'p':
                require(rig && visible()<=4,"invalid rig command");
                payload(RIG,28); break;
            case 'C': chess=true; payload(CHESS,68); break;
            case 'c': {
                uint8_t from=visible(),to=visible(),promotion=visible();
                require(chess && from<64 && to<64 && from!=to && promotion!=1 && promotion<=5,
                        "invalid chess move");
                payload(CHESS,68); break;
            }
            case 'T': {
                unsigned n=visible();
                require(n>0 && n<=128,"invalid text length");
                payload(TEXT,n); break;
            }
            case 'I': visible(); payload(IMAGE,1024); break;
            case 'N': nav=true; break;
            case 'n':
                require(nav,"missing navigation reset");
                skip(4); payload(NAV,40); skip(18); break;
            default: require(false,"unknown tag");
            }
        }
        require(input.eof() && !input.bad(),"read failure");
        require(scores[ALL][DIRECT].whole.bytes>0,"no complete chunks");
        std::cout<<"stream_bytes="<<state.n<<" scored_bytes="<<H*scores[ALL][DIRECT].whole.bytes<<'\n';
        for(unsigned g=0;g<GROUPS;++g) for(unsigned m=0;m<METHODS;++m) scores[g][m].report(g,m);
        for(unsigned g=0;g<GROUPS;++g) if(ranked[g].bytes)
            std::cout<<"group="<<groups[g]<<" method=block chunks="<<ranked[g].bytes
                     <<" exact8="<<ranked[g].hits<<" lost8="<<ranked[g].lost
                     <<" gained8="<<ranked[g].gained<<'\n';
        for(const auto& [source,s]:selected)
            std::cout<<"selected="<<source<<" chunks="<<s.bytes<<" exact8="<<s.hits
                     <<" lost8="<<s.lost<<" gained8="<<s.gained<<'\n';
    }
};
} // namespace

int main(int argc,char** argv) try {
    int end=argc;
    const char* train=nullptr;
    if(argc>=5 && std::string(argv[argc-2])=="--train") { train=argv[argc-1]; end-=2; }
    bool mixed=end==4 && std::string(argv[3])=="mixed";
    if(!(end==3 || (end==4 && (mixed || std::string(argv[3])=="raw"))))
        throw std::invalid_argument("usage: evaluate_ahead MODEL INPUT [raw|mixed] [--train TRAIN_BYTES]");
    std::ifstream in(argv[2],std::ios::binary);
    if(!in) throw std::runtime_error("cannot open evaluation input");
    in.exceptions(std::ios::badbit);
    if(train && std::filesystem::equivalent(argv[2],train))
        throw std::invalid_argument("training and evaluation inputs must be separate");
    const auto controls=train?fitLag(train):std::vector<Future>{};
    const auto model=world::Model::open(argv[1]);
    if(!model.aheadBlocks()) throw std::invalid_argument("no multi-byte training yet");
    Evaluation(model,in,controls).run(mixed);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
