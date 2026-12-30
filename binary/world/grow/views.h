#pragma once
#include "../io.h"
#include "noise.h"

namespace world::grow {

// One fixed (block, visible context, question) roster. The caller guarantees
// unique source groups, fixed roster IDs and exactly one finish per source.
class Views {
    static constexpr unsigned limit=1u<<24, mass=4096, unset=UINT32_MAX;
    using Part=noise::Partition;
    struct Member {
        noise::Profile current{};
        // Disjoint increments for prefixes 1,2,4,8. A common spelling can
        // advance before another appears without contaminating early looks.
        std::array<std::array<uint16_t,256>,4> sums{};
        uint32_t sites=0, votes=0;

        void close() {
            if (!sites) return;
            auto& group=sums[votes<2 ? votes : votes<4 ? 2 : 3];
            std::array<unsigned,256> order{};
            uint32_t left=mass;
            for (unsigned i=0;i<256;++i) {
                uint64_t units=uint64_t(current[i])*mass;
                group[i]+=uint16_t(units/sites);
                left-=uint32_t(units/sites);
                current[i]=uint32_t(units%sites);
                order[i]=i;
            }
            if (left) {
                std::sort(order.begin(),order.end(),[&](unsigned i,unsigned j) {
                    return current[i]!=current[j] ? current[i]>current[j] : i<j;
                });
                for (unsigned i=0;i<left;++i) ++group[order[i]];
            }
            current.fill(0);
            ++votes;
            sites=0;
        }
    };
    std::vector<Member> rows;
    std::array<Part,4> proposals{};
    unsigned tau=unset, stage=0;
    bool reference=false, done=false, missingRef=false;

    Part estimate(unsigned step) const {
        std::vector<noise::Profile> p(n);
        for (unsigned i=0;i<n;++i)
            for (unsigned j=0;j<=step;++j)
                for (unsigned b=0;b<256;++b)
                    p[i][b]+=uint32_t(rows[i].sums[j][b])*(8u>>step);
        return noise::partition(p);
    }
    static void require(bool ok) {
        if (!ok) throw std::runtime_error("invalid growth view state");
    }
    void complete() {
        auto ref=estimate(3);
        missingRef=!ref.k;
        if (ref.k) for (const auto& p:proposals)
            if (p.k) samples.emplace_back(p.strength,noise::reproduced(p,ref));
        done=true;
    }
public:
    unsigned n;
    std::vector<std::pair<unsigned,bool>> samples;
    Part chosen;

    explicit Views(unsigned members=0):n(members) {
        require(n==0 || (n>=10 && n<=16));
        rows.resize(n);
    }
    // Inspect only after closing a source. A first look cannot be made until
    // every spelling is supported. This test never reads an outcome or score.
    bool uncovered() const { return stage==0; }
    bool inReference() const { return reference; }
    // Recomputed from the saved profile sums when loading a completed panel.
    bool missingReference() const { return missingRef; }
    void observe(unsigned ix,uint8_t y) {
        if (done) return;
        auto& r=rows.at(ix);
        if (r.votes<8 && r.sites<limit) {
            ++r.current[y];
            ++r.sites;
        }
    }
    // tau2=0 calibrates. No proposed label is published until all eight
    // disjoint reference views have arrived. A positive threshold is frozen.
    bool finish(unsigned tau2) {
        if (done || !n) return done;
        require(tau2<=131072 && (tau==unset || tau==tau2));
        tau=tau2;
        unsigned available=8;
        for (auto& r:rows) {
            r.close();
            available=std::min(available,r.votes);
        }
        if (reference) {
            if (available==8) complete();
        } else if (available>=(1u<<stage)) {
            auto p=estimate(stage);
            if (tau) {
                if (p.k>=2 && 2*p.strength>=tau) {
                    chosen=std::move(p);
                    done=true;
                }
                if (stage==3) done=true; // an empty chosen means abstain
            } else proposals[stage]=std::move(p);
            ++stage;
            if (stage==4 && !done) {
                for (auto& r:rows) r=Member{};
                reference=true;
            }
        }
        return done;
    }

    void save(std::ostream& out) const {
        auto put=[&](unsigned a){ world::write(out,uint32_t(a)); };
        put(n); put(tau); put(stage); put(reference); put(done);
        for (const auto& r:rows) {
            put(r.votes);
            for (auto v:r.current) put(v);
            for (const auto& group:r.sums) for (auto v:group) world::write(out,v);
        }
        auto savePart=[&](const Part& p) {
            put(p.k); put(p.strength);
            for (unsigned v:p.ids) put(v);
        };
        for (const auto& p:proposals) savePart(p);
        savePart(chosen);
        // Calibration rows are derived from the prefix partitions and
        // reference counts, which are stored exactly.
    }
    static Views load(std::istream& in) {
        auto get=[&]{ return world::read<uint32_t>(in); };
        auto flag=[&]{ unsigned a=get(); require(a<=1); return a!=0; };
        Views v(get());
        v.tau=get(); v.stage=get(); v.reference=flag(); v.done=flag();
        require((v.tau<=131072 || v.tau==unset) && v.stage<=4);
        unsigned available=8;
        for (auto& r:v.rows) {
            r.votes=get(); require(r.votes<=8);
            available=std::min(available,r.votes);
            for (auto& b:r.current) {
                b=get(); require(b<=limit-r.sites); r.sites+=b;
            }
            require(!r.sites || (!v.done && r.votes<8));
            for (unsigned i=0;i<4;++i) {
                unsigned total=0;
                for (auto& b:r.sums[i]) { b=world::read<uint16_t>(in); total+=b; }
                unsigned a=std::min(r.votes,(1u<<i)/2), b=std::min(r.votes,1u<<i);
                require(total==(b-a)*mass);
            }
        }
        auto loadPart=[&](Part& p) {
            p.k=get(); p.strength=get();
            require(p.k<=v.n && p.strength<=65536 && (p.k>=2 || !p.strength));
            if (p.k) {
                unsigned mask=0;
                for (unsigned i=0;i<v.n;++i) {
                    unsigned id=get(); require(id<p.k);
                    mask|=1u<<id;
                    p.ids.push_back(id);
                }
                require(mask==(1u<<p.k)-1);
            }
        };
        for (unsigned i=0;i<4;++i) {
            loadPart(v.proposals[i]);
            require(!v.proposals[i].k || (!v.tau && i<v.stage));
        }
        loadPart(v.chosen);
        if (v.reference) {
            require(!v.tau && v.stage==4 && !v.chosen.k && v.done==(available==8));
            if (v.done) v.complete();
        } else {
            require(v.n || v.tau==unset);
            require(v.tau!=unset || (v.stage==0 && !v.done));
            require(v.done ? v.tau && v.stage && (v.chosen.k || v.stage==4)
                           : !v.chosen.k && v.stage<4);
            require(!v.chosen.k || (v.chosen.k>=2 && 2*v.chosen.strength>=v.tau));
            if (v.n) require(available>=(1u<<v.stage)/2 && available<(1u<<v.stage));
        }
        return v;
    }
};
} // namespace world::grow
