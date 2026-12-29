#pragma once
#include "state.h"

namespace world {
// A repeated byte can introduce a region in which earlier bytes address
// later ones. Discover the marker, spacing, address origin, register and
// replacement from data. No reserved values or predetermined record sizes.
class Edits {
    static constexpr unsigned registers=8;
    struct Rhythm {
        Row gaps;
        unsigned d=0,matches=0;
        void update() {
            d=matches=0;
            for(auto [gap,hits]:gaps.hits)
                if(gap>=4 && hits>=8 && 3u*hits>=gaps.n && hits>matches) {
                    d=gap; matches=hits;
                }
        }
    };
    struct Rule {
        Row values;
        uint32_t same=0;
        std::array<uint32_t,registers> hit{};
    };
    struct Region {
        std::array<uint32_t,128> trials{},same{};
        std::map<uint16_t,Rule> rules;
        bool stable(unsigned j) const {
            return trials[j]>=8 && 4u*same[j]>=3u*trials[j];
        }
    };
    std::array<Rhythm,256> clocks;
    std::map<uint16_t,Region> regions;
    // A common marker can become rare at one particular spacing when
    // unrelated data arrives. Use global frequency for discovery, then
    // retain access by local evidence. Derived entirely from saved rows.
    std::array<std::vector<uint8_t>,256> learned;
    void index(uint16_t id,const Region& g) {
        unsigned d=id&255, reliable=0;
        for(unsigned j=1;j<d;++j) reliable+=g.stable(j);
        auto& keys=learned[id>>8];
        auto pos=std::lower_bound(keys.begin(),keys.end(),d);
        bool present=pos!=keys.end() && *pos==d;
        if(reliable>=4 && !present) keys.insert(pos,uint8_t(d));
        if(reliable<4 && present) keys.erase(pos);
    }
public:
    struct Address {
        unsigned marker=0, period=0, slot=0;
        uint16_t id() const {return uint16_t((marker<<8)|period);}
    };
    struct Effect {
        uint32_t hits=0, n=0;
        unsigned target=0, source=0, bias=0, value=0;
        void apply(Dist& q) const {
            if(n<8 || hits<=n/2) return;
            // Preserve a nonzero opinion from the other routes even for
            // a previously deterministic rule. Never clamp a prediction.
            uint64_t den=uint64_t(n+2)*UNIT;
            auto prior=q;
            q=apportion(den,[&](unsigned i) {
                return uint64_t(n+2-hits)*prior[i]+uint64_t(i==value?hits:0)*UNIT;
            },true);
        }
    };
    Address locate(const State& s,bool retain=false) const {
        Address best;
        unsigned votes=0;
        for(unsigned k=1;k<128 && k<s.n;++k) {
            unsigned b=s.lag(k-1);
            const auto& r=clocks[b];
            // Equally regular markers can be interior constants. Prefer
            // the earlier one, retaining the wider addressable prefix.
            if(r.matches>=votes && k<r.d && s.lag(k+r.d-1)==b) {
                best={b,r.d,k}; votes=r.matches;
            }
            if(retain) for(unsigned d:learned[b]) {
                if(d==r.d || k>=d || s.lag(k+d-1)!=b) continue;
                for(auto [gap,n]:r.gaps.hits) if(gap==d && n>=votes) {
                    best={b,d,k}; votes=n;
                }
            }
        }
        return best;
    }
private:
    template<class F> static void candidates(const State& s,const Address& a,F f,unsigned skip=0) {
        // At current offset k, an earlier register r pointing here has
        // unknown origin h=k-x[r]. Repeated conflicts vote for that h.
        const unsigned k=a.slot,d=a.period;
        for(unsigned r=1;r<k && r<=registers;++r) {
            unsigned raw=s.lag(k-r-1);
            if(raw>k+skip) continue;
            unsigned h=k+skip-raw;
            auto indirect=[&](unsigned j) -> unsigned {
                if(j>=k) return absent;
                unsigned slot=h+s.lag(k-j-1);
                return slot<d?s.lag(k+d-1-slot):absent;
            };
            f(uint16_t((r<<8)|h),r,h,indirect);
        }
    }
public:
    Effect forecast(const State& s,const Address& a,unsigned skip=0) const {
        Effect best;
        auto it=regions.find(a.id());
        if(a.slot>=a.period || skip>=a.period-a.slot || it==regions.end()) return best;
        auto& g=it->second;
        unsigned k=a.slot;
        // A regular interior byte can outlive the region it indicated.
        // Check the last eight already visible, usually persistent slots.
        // If disagreements outnumber matches by two, this alignment has
        // lost its witness. This is a predictive veto, never a hard zero.
        int agreement=0, checked=0;
        for(unsigned j=k-1;j && checked<8;--j) {
            if(g.trials[j]<8 || g.same[j]<=g.trials[j]/2) continue;
            ++checked;
            agreement+=s.lag(k-j-1)==s.lag(k-j-1+a.period)?1:-1;
        }
        if(agreement<=-2) return best;
        // Move only the target. The prefix check, visible registers and
        // read addresses remain in the original observation frame.
        best.n=g.trials[k+skip]; best.hits=g.same[k+skip]; best.value=s.lag(a.period-1-skip);
        uint32_t improvement=4;
        candidates(s,a,[&](uint16_t id,unsigned r,unsigned h,auto indirect) {
            auto found=g.rules.find(id);
            if(found==g.rules.end()) return;
            auto& rule=found->second;
            auto n=rule.values.n;
            if(n<8 || rule.same>=n/2) return;
            auto check=[&](unsigned val,uint32_t hits,unsigned src) {
                if(val<256 && hits>n/2 && hits>rule.same+improvement) {
                    best={hits,n,r,src,h,val};
                    improvement=hits-rule.same;
                }
            };
            for(auto [v,hits]:rule.values.hits) check(v,hits,0);
            for(unsigned j=1;j<=registers;++j) check(indirect(j),rule.hit[j-1],j);
        },skip);
        return best;
    }
    void learn(const State& s,const Address& a,uint8_t y) {
        if(a.period) {
            auto& g=regions[a.id()];
            auto k=a.slot;
            bool wasStable=g.stable(k);
            bool same=s.lag(a.period-1)==y;
            if(g.trials[k]==(1u<<28)) { g.trials[k]/=2; g.same[k]/=2; }
            ++g.trials[k];
            g.same[k]+=same;
            if(wasStable!=g.stable(k)) index(a.id(),g);
            candidates(s,a,[&](uint16_t id,unsigned,unsigned,auto indirect) {
                auto& r=g.rules[id];
                if(r.values.n==(1u<<28)) r=Rule{};
                r.values.add(y);
                r.same+=same;
                for(unsigned j=1;j<=registers;++j) r.hit[j-1]+=indirect(j)==y;
            });
        }
        unsigned d=1;
        while(d<=128 && s.lag(d-1)!=y) ++d;
        auto& clock=clocks[y];
        clock.gaps.add(d<=128?uint8_t(d):0);
        clock.update();
    }
    size_t rules() const {
        size_t n=0;
        for(auto& entry:regions) for(auto& rule:entry.second.rules)
            n+=rule.second.values.n>=8 && 2*rule.second.same<rule.second.values.n;
        return n;
    }
    void save(std::ostream& out) const {
        for(auto& clock:clocks) clock.gaps.save(out);
        count(out,regions.size());
        for(auto& [id,g]:regions) {
            write(out,id);
            for(unsigned i=0;i<128;++i) { write(out,g.trials[i]); write(out,g.same[i]); }
            count(out,g.rules.size());
            for(auto& [key,r]:g.rules) {
                write(out,key); r.values.save(out); write(out,r.same);
                for(auto v:r.hit) write(out,v);
            }
        }
    }
    static Edits load(std::istream& in) {
        Edits e;
        auto valid=[](bool ok) { if(!ok) throw std::runtime_error("invalid edit rule"); };
        for(auto& clock:e.clocks) {
            clock.gaps=Row::load(in);
            for(auto x:clock.gaps.hits) valid(x.first<=128);
            clock.update();
        }
        size_t size=sizeOf(in,256*128);
        while(size--) {
            auto id=read<uint16_t>(in);
            valid((id&255)>=4 && (id&255)<=128 && !e.regions.count(id));
            auto& g=e.regions[id];
            for(unsigned i=0;i<128;++i) {
                g.trials[i]=read<uint32_t>(in); g.same[i]=read<uint32_t>(in);
                valid(g.trials[i]<=(1u<<28) && g.same[i]<=g.trials[i]);
            }
            e.index(id,g);
            auto nr=sizeOf(in,registers*128);
            while(nr--) {
                auto key=read<uint16_t>(in);
                valid((key>>8)>=1 && unsigned(key>>8)<=registers && (key&255)<128 && !g.rules.count(key));
                auto& r=g.rules[key];
                r.values=Row::load(in); r.same=read<uint32_t>(in);
                valid(r.values.n<=(1u<<28) && r.same<=r.values.n);
                for(auto& v:r.hit) { v=read<uint32_t>(in); valid(v<=r.values.n); }
            }
        }
        return e;
    }
};
} // namespace world
