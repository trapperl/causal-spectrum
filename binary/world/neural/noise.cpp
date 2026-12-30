// One fixed, anonymous four-bit block per table. The wrapper supplies exactly
// one 16x256 histogram of future observations per training source per table.
#include "../grow/views.h"
#include "../state.h"
#include <cstring>
#include <deque>
#include <memory>
#include <sstream>

namespace {
using namespace world;
using grow::Views;
namespace nz=grow::noise;
using U=uint32_t;
using L=uint64_t;
using Samples=std::vector<std::pair<unsigned,bool>>;
using Hist=std::array<U,256>;
using Labels=std::array<U,16>;
constexpr unsigned tables=48, capacity=96, timeout=256, intake=8;
constexpr U maxSites=1u<<20, magic=0x314e5343;
constexpr unsigned minPanels=24, minEach=20;
void require(bool ok) { if(!ok) throw std::runtime_error("invalid noise evidence"); }
U total(const Hist& h) {
    L n=0;
    for(auto a:h) n+=a;
    require(n<=L(intake)*maxSites);
    return U(n);
}
void combine(Hist& y,const Hist& x) {
    for(unsigned b=0;b<256;++b) y[b]+=x[b];
}
// Add-one smoothing on all 256 future symbols, Q16 log loss. A table holds
// at most 8 * 2^20 training observations and sees <=2^20 sites per update.
L loss(const Hist& row,const U* y) {
    U denominator=log2q(total(row)+256);
    L bits=0;
    for(unsigned b=0;b<256;++b) if(y[b])
        bits+=L(y[b])*(denominator-log2q(row[b]+1));
    return bits;
}

enum Phase : U { Screen, Looking, Confirm, Active };
enum Count : unsigned {
    Sources, Updates, Rosters, TooFew, Complete, NoReference, NoPrefix,
    Expired, Passed, Abstained, Promoted, Rejected, Revoked, NCounts
};
using Counters=std::array<L,NCounts>;

struct Panel {
    Phase phase=Screen;
    U age=0, mask=0, half=0, tested=0;
    Labels votes{}, labels{};
    std::array<Hist,16> rows{};
    Views views{0};
    L pooledLoss=0, marginalLoss=0;

    unsigned members() const { return unsigned(__builtin_popcount(mask)); }
    // Unrepresented spellings always retain their own independent ID.
    void propose() {
        const auto& p=views.chosen;
        require(p.ids.size()==members() && p.k>=2);
        U ix=0,singleton=p.k;
        for(unsigned i=0;i<16;++i)
            labels[i]=(mask>>i)&1u?p.ids[ix++]:singleton++;
        phase=Confirm;
        age=0;
        views=Views{};
    }
    void screen(const U* data,Counters& counts) {
        for(unsigned i=0;i<16;++i) {
            bool present=false;
            for(unsigned b=0;b<256;++b) {
                U x=data[256*i+b];
                rows[i][b]+=x;
                present|=x!=0;
            }
            votes[i]+=present;
        }
        if(age<intake) return;
        // Select the roster *only* from incidence. The response histograms
        // above are frozen here for the separate future comparison.
        for(unsigned i=0;i<16;++i) if(votes[i]>=2) mask|=1u<<i;
        if(members()<10) {
            ++counts[TooFew];
            *this=Panel{};
            return;
        }
        ++counts[Rosters];
        phase=Looking;
        views=Views(members());
        age=0;
    }
    void look(const U* data,U tau,Counters& counts,Samples& pending) {
        unsigned ix=0;
        for(unsigned i=0;i<16;++i) if(mask&(1u<<i)) {
            for(unsigned b=0;b<256;++b)
                for(U n=data[256*i+b];n;--n) views.observe(ix,uint8_t(b));
            ++ix;
        }
        if(!views.finish(tau)) {
            if(age>=timeout) { ++counts[Expired]; *this=Panel{}; }
            return;
        }
        if(!tau) {
            ++counts[Complete];
            if(views.missingReference()) ++counts[NoReference];
            else if(views.samples.empty()) ++counts[NoPrefix];
            else pending=std::move(views.samples);
        } else if(views.chosen.k) {
            ++counts[Passed];
            propose();
            return;
        } else ++counts[Abstained];
        *this=Panel{};
    }
    void verify(const U* data,Counters& counts) {
        // Two non-overlapping subsequent source windows. Each must cover
        // *every* selected spelling and beat the marginal. No single member
        // may lose to its own separate row on any of these sources or later.
        Hist marginal{};
        std::array<Hist,16> pooled{};
        for(unsigned i=0;i<16;++i) if(mask&(1u<<i)) {
            combine(marginal,rows[i]);
            combine(pooled[labels[i]],rows[i]);
        }
        auto cancel=[&]() {
            ++counts[phase==Active?Revoked:Rejected];
            *this=Panel{};
        };
        for(unsigned i=0;i<16;++i) if(mask&(1u<<i)) {
            auto y=data+256*i;
            auto present=std::any_of(y,y+256,[](U n){return n!=0;});
            if(!present) continue;
            L shared=loss(pooled[labels[i]],y);
            if(shared>loss(rows[i],y)) { cancel(); return; }
            pooledLoss+=shared;
            marginalLoss+=loss(marginal,y);
            tested|=1u<<i;
        }
        if(tested==mask) {
            if(pooledLoss>=marginalLoss) { cancel(); return; }
            if(phase==Confirm && ++half==2) {
                phase=Active;
                ++counts[Promoted];
            }
            pooledLoss=marginalLoss=0;
            age=tested=0;
        } else if(age>=timeout) {
            ++counts[Expired];
            cancel();
        }
    }
    void observe(const U* data,U tau,Counters& counts,Samples& pending) {
        ++age;
        if(phase==Screen) screen(data,counts);
        else if(phase==Looking) look(data,tau,counts,pending);
        else verify(data,counts);
    }
    void save(std::ostream& out) const {
        for(U x:{U(phase),age,mask,half,tested}) write(out,x);
        for(auto x:votes) write(out,x);
        for(auto x:labels) write(out,x);
        for(auto& row:rows) for(auto x:row) write(out,x);
        write(out,pooledLoss); write(out,marginalLoss);
        views.save(out);
    }
    void load(std::istream& in,U tau) {
        auto get=[&](){return read<U>(in);};
        phase=Phase(get()); age=get();mask=get();half=get();tested=get();
        require(phase<=Active && age<timeout && mask<65536 && (tested&~mask)==0);
        for(auto& x:votes) { x=get();require(x<=intake); }
        for(auto& x:labels) { x=get();require(x<16); }
        L all=0;
        U supported=0;
        for(unsigned i=0;i<16;++i) {
            for(auto& x:rows[i]) x=get();
            auto n=total(rows[i]);
            require(n>=votes[i] && n<=maxSites*votes[i]);
            all+=n;
            if(votes[i]>=2) supported|=1u<<i;
        }
        require(all<=L(maxSites)*intake);
        pooledLoss=read<L>(in);marginalLoss=read<L>(in);
        require(pooledLoss<=(L(1)<<50) && marginalLoss<=(L(1)<<50));
        views=Views::load(in);
        if(phase==Screen) require(!mask && age<intake);
        else require(members()>=10 && mask==supported);
        require(views.n==(phase==Looking?members():0) && !views.chosen.k && views.samples.empty());
        if(phase<Confirm) {
            require(!half && !tested && !pooledLoss && !marginalLoss);
            return;
        }
        require(tau && (phase==Active?half==2:half<2));
        Labels sizes{};
        for(unsigned i=0;i<16;++i) if(mask&(1u<<i)) ++sizes[labels[i]];
        unsigned k=0;
        while(k<16 && sizes[k]>=5) ++k;
        require(k>=2);
        for(unsigned i=k;i<16;++i) require(!sizes[i]);
        for(unsigned i=0;i<16;++i) if(!(mask&(1u<<i))) require(labels[i]==k++);
    }
};

void store(std::ostream& out,const Samples& samples) {
    write(out,U(samples.size()));
    for(auto [s,b]:samples) {write(out,U(s));write(out,uint8_t(b));}
}
Samples restore(std::istream& in) {
    Samples samples;
    U n=read<U>(in); require(n<=4);
    while(n--) {
        auto s=read<U>(in);
        auto b=read<uint8_t>(in);
        require(s<=65536 && b<2);
        samples.emplace_back(s,b!=0);
    }
    return samples;
}

struct Bank {
    U tau=0,source=0;
    L updated=0;
    Counters counts{};
    std::array<Panel,tables> panel{};
    std::array<Samples,tables> pending{};
    std::deque<Samples> window;

    struct Support {
        Samples all;
        U yes=0,no=0;
        U cutoff(unsigned n) const {
            return n>=minPanels && yes>=minEach && no>=minEach?nz::cutoff(all):0;
        }
    };
    Support support() const {
        Support s;
        for(auto& rows:window) for(auto row:rows) {
            s.all.push_back(row);
            ++(row.second?s.yes:s.no);
        }
        return s;
    }
    void advance(U next) {
        // Table order within the same source has no effect. Only completed
        // earlier sources can contribute to a threshold at this boundary.
        bool changed=false;
        for(auto& p:pending) if(!p.empty()) {
            if(window.size()==capacity) window.pop_front();
            window.push_back(std::move(p));
            p.clear();
            changed=true;
        }
        if(changed && !tau) {
            tau=support().cutoff(unsigned(window.size()));
            if(tau) for(auto& p:panel) p=Panel{};
        }
        source=next;
        updated=0;
        ++counts[Sources];
    }
    void observe(U id,U src,const U* data) {
        require(id<tables && src>=source);
        L n=0;
        for(unsigned j=0;j<4096;++j) n+=data[j];
        require(n<=maxSites);
        if(!counts[Sources] || src!=source) advance(src);
        const auto bit=L(1)<<id;
        require(!(updated&bit));
        updated|=bit;
        ++counts[Updates];
        panel[id].observe(data,tau,counts,pending[id]);
    }
    void stats(L* out) const {
        for(auto v:counts) *out++=v;
        auto s=support();
        auto need=[&](L n,L have) {return tau || n<=have?L(0):n-have;};
        for(auto v:{L(tau),L(window.size()),L(s.yes),L(s.no),need(minPanels,window.size()),
                    need(minEach,s.yes),need(minEach,s.no)}) *out++=v;
        std::array<L,4> sessions{};
        L waiting=0;
        for(unsigned j=0;j<tables;++j) {
            ++sessions[panel[j].phase];
            waiting+=!pending[j].empty();
        }
        for(auto v:sessions) *out++=v;
        *out++=waiting;
        *out=source;
    }
    std::string save() const {
        std::ostringstream out;
        write(out,magic); write(out,tau); write(out,source); write(out,updated);
        for(auto x:counts) write(out,x);
        write(out,U(window.size()));for(auto& p:window) store(out,p);
        for(auto& p:pending) store(out,p);
        for(auto& p:panel) p.save(out);
        return out.str();
    }
    void load(const std::string& data) {
        std::istringstream in(data);
        require(read<U>(in)==magic);
        tau=read<U>(in);source=read<U>(in);updated=read<L>(in);
        require(updated<(L(1)<<tables));
        for(auto& x:counts) x=read<L>(in);
        require(bool(updated)==bool(counts[Sources]) && counts[Sources]<=L(source)+1 &&
                counts[Updates]>=counts[Sources] && counts[Updates]<=tables*counts[Sources]);
        U n=read<U>(in);require(n<=capacity && n<=counts[Complete]);
        for(U j=0;j<n;++j) {
            auto p=restore(in);require(!p.empty());
            window.push_back(std::move(p));
        }
        require(tau==support().cutoff(n));
        for(unsigned j=0;j<tables;++j) {
            pending[j]=restore(in);
            require(pending[j].empty() || (!tau && (updated&(L(1)<<j))));
        }
        for(auto& p:panel) p.load(in,tau);
        require(in.peek()==EOF);
    }
};
} // namespace

// No exceptions cross the Python ABI. The Python side checks lengths and
// owns each handle for its lifetime. Each bank is used by one training stream.
extern "C" {
void* cs173_new() noexcept {
    try { return new Bank; } catch(...) { return nullptr; }
}
void cs173_free(Bank* b) noexcept { delete b; }
int cs173_observe(Bank* b,U id,U src,const U* data) noexcept {
    try { b->observe(id,src,data);return 1; } catch(...) { return 0; }
}
int cs173_groups(Bank* b,U id,U* out) noexcept {
    if(id>=tables || b->panel[id].phase!=Active) return 0;
    auto& ids=b->panel[id].labels;
    std::copy(ids.begin(),ids.end(),out);return 1;
}
int cs173_stats(Bank* b,L* out,U n) noexcept {
    if(n!=NCounts+13) return 0;
    try { b->stats(out);return 1; } catch(...) { return 0; }
}
U cs173_save(Bank* b,char* out,U n) noexcept {
    try {
        auto data=b->save();
        if(data.size()>n) return 0;
        std::memcpy(out,data.data(),data.size());
        return U(data.size());
    } catch(...) { return 0; }
}
void* cs173_load(const char* data,U n) noexcept {
    try {
        auto b=std::make_unique<Bank>();
        b->load(std::string(data,n));
        return b.release();
    } catch(...) { return nullptr; }
}
}
