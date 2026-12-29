// Frozen development check. The environment supplies legal moves and real
// observations. The model receives the same wire format as experience.cpp.
#include "world.h"
#include "../v1/chess.h"
#include <iostream>

namespace {
using namespace world;
using Position = std::array<uint8_t,68>;
Position encode(const v1::Board& p) {
    Position b{};
    for (int i=0;i<64;++i) b[i]=uint8_t(p.b[i]);
    b[64]=uint8_t(p.turn<0);
    b[65]=uint8_t(p.rights);
    b[66]=uint8_t(p.ep+1);
    b[67]=uint8_t(p.half);
    return b;
}
uint8_t top(const Dist& q) {
    return uint8_t(std::max_element(q.begin(),q.end())-q.begin());
}

struct Check {
    const Model& m;
    State s;
    uint64_t bytes=0, hits=0, loss=0;
    int plies=0, changed=0, forced=0, forcedChanged=0, forcedArrival=0;
    int freeRight=0, freeChanged=0, freeArrival=0, exactBoard=0, exactState=0, legal=0;
    std::vector<bool> solved{}, complete{};

    bool text(std::istream& in) {
        uint8_t data[128];
        in.read(reinterpret_cast<char*>(data),sizeof data);
        auto n=in.gcount();
        if (!n) return false;
        m.advance(s,'T');
        m.advance(s,uint8_t(n));
        for (int i=0;i<n;++i) {
            auto q=m.forecast(s);
            hits+=top(q)==data[i];
            loss+=log2q(UNIT)-log2q(q[data[i]]);
            ++bytes;
            m.advance(s,data[i]);
        }
        return true;
    }

    void game(uint64_t seed,std::istream& in) {
        const auto& rules=v1::Rules::get();
        v1::Rng choices(seed);
        auto p=rules.start();
        m.advance(s,'C');
        for (auto b:encode(p)) m.advance(s,b);
        std::vector<std::pair<int,v1::Board>> moves;
        std::vector<uint64_t> seen;
        for (int ply=0;ply<32;++ply) {
            if (rules.bare(p) || std::count(seen.begin(),seen.end(),p.key)>=2) break;
            seen.push_back(p.key);
            rules.moves(p,moves);
            if (moves.empty()) break;
            const auto& [a,next]=moves[choices.below(int(moves.size()))];
            for (int b:{int('c'),a&63,(a>>6)&63,a>>12}) m.advance(s,uint8_t(b));

            // No true square, legality constraint or teacher signal on this branch.
            State branch=s;
            Position predicted{};
            for (auto& b:predicted) {
                b=top(m.forecast(branch));
                m.advance(branch,b);
            }
            const auto truth=encode(next);
            solved.push_back(std::equal(predicted.begin(),predicted.begin()+64,truth.begin()));
            exactBoard+=solved.back();
            complete.push_back(predicted==truth);
            exactState+=complete.back();
            legal+=std::any_of(moves.begin(),moves.end(),
                [&](const auto& v){return encode(v.second)==predicted;});

            // Real trajectory, including all earlier true squares of this board.
            for (int j=0;j<64;++j) {
                bool diff=uint8_t(p.b[j])!=truth[j];
                bool correct=top(m.forecast(s))==truth[j], sampled=predicted[j]==truth[j];
                changed+=diff;
                forced+=correct; forcedChanged+=correct && diff;
                freeRight+=sampled; freeChanged+=sampled && diff;
                if (j==((a>>6)&63)) { forcedArrival+=correct; freeArrival+=sampled; }
                m.advance(s,truth[j]);
            }
            for (int j=64;j<68;++j) m.advance(s,truth[j]);
            p=next;
            ++plies;
            if (ply%8==7) text(in);
        }
    }
};
} // namespace

int main(int argc,char** argv) try {
    if (argc<3 || argc>6)
        throw std::invalid_argument("check_stream MODEL HELD_BACK_TEXT [REFERENCE [SEED [both|plain|unguarded]]]");
    uint64_t seed=argc>=5?std::stoull(argv[4]):7722301;
    std::ifstream in(argv[2],std::ios::binary);
    if (!in) throw std::runtime_error("cannot open held-back text");
    in.exceptions(std::ios::badbit);
    auto m=Model::open(argv[1]);
    if(argc==6) {
        std::string mode=argv[5];
        if(mode=="plain") m.useRecall(Recall::Plain);
        else if(mode=="unguarded") m.useRecall(Recall::Unguarded);
        else if(mode!="both") throw std::invalid_argument("unknown ablation");
    }
    // Preserve the original live-state check for a single model. For
    // paired tests start both histories empty and feed identical bytes.
    Check c{m,argc==3?m.state():m.start()};
    for (int g=0;g<10;++g) c.game(seed+g,in);
    while (c.text(in)) {}
    if (!c.bytes) throw std::runtime_error("empty held-back text");
    if (argc>=4) {
        const auto original=Model::open(argv[3]);
        Check old{original,original.start()};
        in.clear(); in.seekg(0);
        if(!in) throw std::runtime_error("cannot rewind text");
        for(int g=0;g<10;++g) old.game(seed+g,in);
        if(c.plies!=old.plies) throw std::logic_error("unpaired trajectories");
        unsigned kept=0,full=0;
        for(int i=0;i<c.plies;++i) {
            kept+=old.solved[i] && c.solved[i];
            full+=old.complete[i] && c.complete[i];
        }
        std::cout<<"seed="<<seed<<" old_exact="<<old.exactBoard<<" kept="<<kept
                 <<" lost="<<old.exactBoard-kept<<" gained="<<c.exactBoard-kept
                 <<" old_full="<<old.exactState<<" full_kept="<<full
                 <<" full_lost="<<old.exactState-full<<" full_gained="<<c.exactState-full<<'\n';
    }
    std::cout<<"games=10 plies="<<c.plies<<" squares="<<64*c.plies<<" changed="<<c.changed
             <<" copy_correct="<<64*c.plies-c.changed<<" copy_changed=0\n"
             <<"teacher_forced_correct="<<c.forced<<" changed_correct="<<c.forcedChanged
             <<" arrival_correct="<<c.forcedArrival<<'\n'
             <<"free_greedy_correct="<<c.freeRight<<" changed_correct="<<c.freeChanged
             <<" arrival_correct="<<c.freeArrival<<" exact_board64="<<c.exactBoard
             <<" exact_state68="<<c.exactState<<" any_legal_state68="<<c.legal<<'\n'
             <<"text_bytes="<<c.bytes<<" top1="<<c.hits<<" bits_q16="<<c.loss
             <<" bits_per_byte_q16="<<c.loss/c.bytes<<'\n';
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
