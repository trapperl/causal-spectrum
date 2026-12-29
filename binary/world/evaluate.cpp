// Frozen, teacher-forced next-byte scores. All files start with empty history.
// Mixed framing assigns observations to report rows only. Never reset on a
// tag, feed a group ID to the model, or update parameters during evaluation.
#include "world.h"
#include <iostream>
#include <memory>
#include <numeric>

namespace {
using namespace world;
enum Group {
    ALL, PAYLOAD, TAGS, TEXT_LENGTH, TEXT, RIG_ACTION, RIG, CHESS_MOVE, CHESS,
    IMAGE_LABEL, IMAGE, NAV_META, NAV, NAV_PLAN, GROUPS
};
constexpr const char* names[] = {
    "all", "payload", "tags", "text_length", "text", "rig_action", "rig",
    "chess_move", "chess", "image_label", "image", "nav_meta", "nav", "nav_plan"
};
static_assert(sizeof(names)/sizeof(*names)==GROUPS);

struct Score {
    uint64_t bytes=0, top1=0, bits=0, guarded=0, kept=0, lost=0, gained=0;
    void add(bool correct,uint32_t loss,bool protectedRead,bool oldHit) {
        if (bits>UINT64_MAX-loss || bytes==UINT64_MAX) throw std::overflow_error("score overflow");
        ++bytes;
        top1+=correct;
        guarded+=protectedRead;
        kept+=oldHit && correct;
        lost+=oldHit && !correct;
        gained+=!oldHit && correct;
        bits+=loss;
    }
    void report(const char* name,bool paired) const {
        if (!bytes) return;
        std::cout<<"group="<<name<<" bytes="<<bytes<<" top1="<<top1
                 <<" top1_ppm="<<uint64_t(__uint128_t(top1)*1000000/bytes)
                 <<" bits_q16="<<bits<<" bits_per_byte_q16="<<bits/bytes
                 <<" protected="<<guarded;
        if(paired) std::cout<<" kept="<<kept<<" lost="<<lost<<" gained="<<gained;
        std::cout<<'\n';
    }
};

class Check {
    const Model& model;
    State state;
    const Model* reference;
    State previous;
    std::istream& in;
    std::array<Score,GROUPS> scores{};

    void require(bool valid,const char* reason) const {
        if (!valid) throw std::runtime_error(std::string(reason)+" after "+
                                             std::to_string(scores[ALL].bytes)+" bytes");
    }
    uint8_t step(Group group) {
        const auto f=model.explain(state);
        const auto& p=f.q;
        require(!f.protectedRead || p==f.beforeRecall,"protected law changed");
        int baseline=-1;
        if(reference) {
            auto old=reference->forecast(previous);
            baseline=int(std::max_element(old.begin(),old.end())-old.begin());
        }
        char input;
        require(bool(in.get(input)),"truncated record");
        uint8_t b=uint8_t(input);
        require(p[b] && std::accumulate(p.begin(),p.end(),uint64_t(0))==UNIT,"invalid forecast");
        uint32_t loss=log2q(UNIT)-log2q(p[b]);
        bool hit=std::max_element(p.begin(),p.end())==p.begin()+b;
        scores[ALL].add(hit,loss,f.protectedRead,baseline==b);
        if (group!=ALL) scores[group].add(hit,loss,f.protectedRead,baseline==b);
        if (group==RIG || group==CHESS || group==TEXT || group==IMAGE || group==NAV)
            scores[PAYLOAD].add(hit,loss,f.protectedRead,baseline==b);
        model.advance(state,b);
        if(reference) reference->advance(previous,b);
        return b;
    }
    void take(Group group,unsigned n) { for (unsigned i=0;i<n;++i) step(group); }

public:
    Check(const Model& m,std::istream& input,const Model* ref):
        model(m),state(m.start()),reference(ref),in(input) {}
    void run(bool mixed) {
        bool rig=false,chess=false,nav=false;
        while (in.peek()!=std::char_traits<char>::eof()) {
            if (!mixed) { step(ALL); continue; }
            switch (step(TAGS)) {
            case 'P': rig=true; take(RIG,28); break;
            case 'p':
                require(rig,"rig step before initial frame");
                require(step(RIG_ACTION)<=4,"invalid rig command");
                take(RIG,28);
                break;
            case 'C': chess=true; take(CHESS,68); break;
            case 'c': {
                require(chess,"move before initial position");
                auto from=step(CHESS_MOVE), to=step(CHESS_MOVE), promotion=step(CHESS_MOVE);
                require(from<64 && to<64 && from!=to && promotion!=1 && promotion<=5,
                        "invalid move encoding");
                take(CHESS,68);
                break;
            }
            case 'T': {
                auto n=step(TEXT_LENGTH);
                require(n && n<=128,"invalid text length");
                take(TEXT,n);
                break;
            }
            case 'I': step(IMAGE_LABEL); take(IMAGE,1024); break;
            case 'N': nav=true; break;
            case 'n':
                require(nav,"navigation shot before reset");
                take(NAV_META,4); take(NAV,40); take(NAV_PLAN,18);
                break;
            default: require(false,"unknown record tag");
            }
        }
        require(in.eof() && !in.bad(),"read failure");
        require(scores[ALL].bytes>0,"empty input");
        for (int j=0;j<GROUPS;++j) scores[j].report(names[j],reference!=nullptr);
    }
};
} // namespace

int main(int argc,char** argv) try {
    int end=argc;
    auto mode=world::Recall::Both;
    std::unique_ptr<world::Model> reference;
    if(end>=5 && std::string(argv[end-2])=="--compare") {
        reference=std::make_unique<world::Model>(world::Model::open(argv[end-1]));
        end-=2;
    }
    if(end>=4) {
        std::string name=argv[end-1];
        if(name=="plain") { mode=world::Recall::Plain; --end; }
        if(name=="match") { mode=world::Recall::Match; --end; }
        if(name=="recent") { mode=world::Recall::Recent; --end; }
        if(name=="local") { mode=world::Recall::Local; --end; }
        if(name=="both") --end;
        if(name=="unguarded") { mode=world::Recall::Unguarded; --end; }
    }
    bool mixed=end==4 && std::string(argv[3])=="mixed";
    if (!(end==3 || (end==4 && (mixed || std::string(argv[3])=="raw"))))
        throw std::invalid_argument("usage: evaluate MODEL INPUT [raw|mixed] [plain|match|recent|local|both|unguarded] [--compare OLD_MODEL]");
    std::ifstream in(argv[2],std::ios::binary);
    if (!in) throw std::runtime_error("cannot open evaluation input");
    in.exceptions(std::ios::badbit);
    auto model=world::Model::open(argv[1]);
    model.useRecall(mode);
    Check(model,in,reference.get()).run(mixed);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
