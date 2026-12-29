// Each closure on the raw stream starts three independent forecasts.
// Label rows can score a suffix. The "whole" subset counts labels long
// enough to cover their target. Spelling rows instead predict complete
// byte strings over ALL targets, including out-of-vocabulary events.
// Assembled predictions compose raw bytes and can match unknown strings.
#include "world.h"
#include <array>
#include <bitset>
#include <fstream>
#include <iostream>

namespace {
using namespace world;
constexpr std::array<unsigned,3> leads{1,2,4};
constexpr unsigned maxLabel=8192;

uint64_t meanQ16(uint64_t sum,uint64_t n) {
    return n?uint64_t((__uint128_t(sum)<<16)/n):0;
}

struct Origin {
    uint64_t time=0;
    uint32_t label=0;
    std::array<uint32_t,leads.size()> local{}, global{}, word{};
    std::array<Bytes,leads.size()> assembled{};
    Bytes spelling;
};

struct WordScore {
    uint64_t n=0, known=0, hits=0, global=0, repeat=0, fallback=0;
    uint64_t assembled=0, assembledUnknown=0;
    void add(const Origin& o,unsigned j,uint32_t baseline,uint32_t target,const Bytes& raw) {
        ++n;
        fallback+=!o.word[j];
        // Unknown targets are misses even when the forecast ID is zero.
        if(target) {
            ++known;
            hits+=(o.word[j]?o.word[j]:baseline)==target;
            global+=baseline==target;
        }
        repeat+=o.spelling==raw; // includes identical unknown strings
        if(o.assembled[j]==raw) {
            ++assembled;
            assembledUnknown+=!target;
        }
    }
    void report(unsigned level,unsigned ahead) const {
        std::cout<<"metric=spelling level="<<level<<" events_ahead="<<ahead
                 <<" targets="<<n<<" known_targets="<<known<<" unknown_targets="<<n-known
                 <<" hits="<<hits<<" global="<<global<<" repeat="<<repeat
                 <<" fallback="<<fallback<<" assembled="<<assembled
                 <<" assembled_unknown="<<assembledUnknown<<'\n';
    }
};

struct Score {
    uint64_t n=0, hits=0, global=0, repeat=0, fallback=0;
    uint64_t whole=0, wholeHits=0, wholeGlobal=0, wholeRepeat=0;
    uint64_t leadSum=0, minimum=UINT64_MAX, maximum=0;
    void add(const Origin& o,unsigned j,uint64_t time,uint32_t target,bool full) {
        auto gap=time-o.time;
        if(gap>UINT64_MAX-leadSum) throw std::overflow_error("lead total overflow");
        leadSum+=gap;
        minimum=std::min(minimum,gap);
        maximum=std::max(maximum,gap);
        auto prediction=o.local[j]?o.local[j]:o.global[j];
        ++n;
        fallback+=!o.local[j];
        hits+=prediction==target;
        global+=o.global[j]==target;
        repeat+=o.label==target;
        if(full) {
            ++whole;
            wholeHits+=prediction==target;
            wholeGlobal+=o.global[j]==target;
            wholeRepeat+=o.label==target;
        }
    }
    void report(unsigned level,unsigned ahead) const {
        std::cout<<"level="<<level<<" events_ahead="<<ahead<<" targets="<<n
                 <<" hits="<<hits<<" global="<<global<<" repeat="<<repeat
                 <<" fallback="<<fallback<<" whole_targets="<<whole
                 <<" whole_hits="<<wholeHits<<" whole_global="<<wholeGlobal
                 <<" whole_repeat="<<wholeRepeat<<" min_lead="<<(n?minimum:0)
                 <<" max_lead="<<maximum<<" mean_lead_q16="<<meanQ16(leadSum,n)<<'\n';
    }
};

struct Level {
    std::array<Origin,leads.back()> pending{};
    std::array<Score,leads.size()> scores{};
    std::array<WordScore,leads.size()> words{};
    std::array<uint32_t,leads.size()> labelGlobal{}, wordGlobal{};
    std::bitset<maxLabel+1> labels;
    uint64_t count=0, through=0, whole=0;
    unsigned minimum=UINT16_MAX, maximum=0;
    void close(const Model& model,const State& s,unsigned l) {
        const auto& e=s.events[l];
        if(e.age || !e.id) return;
        if(e.id>maxLabel || !e.span || e.span!=s.n-through || e.span>s.ring.size() ||
           model.dictionary().depth(e.id)>e.span)
            throw std::logic_error("invalid event closure");
        Bytes spelling(e.span);
        for(unsigned i=0;i<e.span;++i) spelling[i]=uint8_t(s.lag(e.span-1-i));
        if(e.word && model.eventWord(l,e.word)!=spelling)
            throw std::logic_error("event spelling disagrees with stream");
        // The checkpoint stays frozen. Cache the global modes once.
        if(!count) for(unsigned j=0;j<leads.size();++j) {
            labelGlobal[j]=model.eventGuess(l,0,j);
            wordGlobal[j]=model.wordGuess(l,0,j);
        }
        const bool full=model.dictionary().depth(e.id)==e.span;
        labels.set(e.id);
        whole+=full;
        through=s.n;
        minimum=std::min(minimum,unsigned(e.span));
        maximum=std::max(maximum,unsigned(e.span));

        // Score even the oldest pending prediction before reusing its slot.
        for(unsigned j=0;j<leads.size();++j) if(count>=leads[j]) {
            auto& o=pending[(count-leads[j])%pending.size()];
            scores[j].add(o,j,s.n,e.id,full);
            words[j].add(o,j,wordGlobal[j],e.word,spelling);
        }
        auto& next=pending[count%pending.size()];
        next.time=s.n;
        next.label=e.id;
        next.spelling=std::move(spelling);
        next.assembled=model.composeEvents(s,l);
        for(unsigned j=0;j<leads.size();++j) {
            next.local[j]=model.eventGuess(l,e.id,j);
            next.global[j]=labelGlobal[j];
            next.word[j]=e.word?model.wordGuess(l,e.word,j):0;
        }
        ++count;
    }
    void report(unsigned level,uint64_t length) const {
        std::cout<<"level="<<level<<" closed="<<count<<" labels="<<labels.count()
                 <<" whole="<<whole<<" suffix="<<count-whole
                 <<" min_span="<<(count?minimum:0)<<" max_span="<<maximum
                 <<" mean_span_q16="<<meanQ16(through,count)
                 <<" closed_bytes="<<through<<" open_bytes="<<length-through<<'\n';
        for(unsigned j=0;j<scores.size();++j) scores[j].report(level,leads[j]);
        for(unsigned j=0;j<words.size();++j) words[j].report(level,leads[j]);
    }
};
} // namespace

int main(int argc,char** argv) try {
    if(argc!=3) throw std::invalid_argument("check_symbols MODEL INPUT");
    std::ifstream in(argv[2],std::ios::binary);
    if(!in) throw std::runtime_error("cannot open input");
    in.exceptions(std::ios::badbit);
    const auto m=Model::open(argv[1]);
    if(!m.eventBytes()) throw std::invalid_argument("no event training yet");
    auto s=m.start();
    std::array<Level,std::tuple_size<EventStack>::value> levels{};
    char b;
    while(in.get(b)) {
        m.advance(s,uint8_t(b));
        for(unsigned l=0;l<levels.size();++l) levels[l].close(m,s,l);
    }
    if(!in.eof() || !s.n) throw std::runtime_error("empty or unreadable input");
    std::cout<<"stream_bytes="<<s.n<<'\n';
    for(unsigned l=0;l<levels.size();++l) levels[l].report(l+1,s.n);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
