#pragma once
#include "discover.h"
#include "views.h"

namespace world::grow {

// One discovery roster per active scope. A source ends exactly once, after
// its final real observation. Source numbers are consecutive across resumes.
struct Bank {
    u32 tau2=0;       // frozen doubled Q16 threshold, 0 while calibrating
    u64 completed=0;  // calibration panels reaching the end of both banks

    size_t size() const {
        size_t n=0;
        for (const auto& list:active) n+=list.size();
        return n;
    }
    bool available(unsigned owner) const {
        if (owner>=contexts) return false;
        const auto& list=active[owner/257];
        return list.size()<perLane && std::none_of(list.begin(),list.end(),
            [owner](const auto& p){ return p.rule.owner==owner; });
    }
    void start(Rule r,u64 source) {
        if (!available(r.owner) || r.cells.size()<10 || r.cells.size()>16) return;
        ensure(!r.noisy && !r.retired && r.signal==missing);
        auto& list=active[r.owner/257];
        const unsigned n=unsigned(r.cells.size());
        list.push_back({std::move(r),source,Views(n)});
    }
    template<class Key>
    void observe(unsigned lane,unsigned specific,unsigned char b,u64 source,Key key) {
        for (auto& p:active.at(lane)) {
            const Rule& r=p.rule;
            if ((r.owner!=lane*257 && r.owner!=specific) || source<=p.born ||
                source-p.born>lifetime) continue;
            int i=r.lookup(key(r));
            if (i>=0) p.views.observe(unsigned(i),b);
        }
    }
    template<class Stage>
    void finish(u64 source,Stage stage) {
        const u64 before=completed;
        for (auto& list:active) {
            auto it=list.begin();
            while (it!=list.end()) {
                ensure(source>=it->born);
                const auto age=source-it->born;
                if (!age) { ++it; continue; }
                if (age<=lifetime && it->views.finish(tau2)) {
                    if (!tau2) {
                        bump(completed);
                        if (!it->views.samples.empty()) {
                            if (calibration.size()==capacity) calibration.pop_front();
                            calibration.push_back(std::move(it->views.samples));
                        }
                    } else if (it->views.chosen.k) {
                        // Use evidence to choose the grouping only. Keep the
                        // discovery counts, with a subsequent forward contest.
                        Rule& r=it->rule;
                        const auto& ids=it->views.chosen.ids;
                        ensure(ids.size()==r.cells.size());
                        for (size_t j=0;j<ids.size();++j) r.cells[j].id=u16(ids[j]);
                        r.rebuild();
                        r.noisy=true;
                        stage(std::move(r));
                    }
                } else if (age<lifetime) { ++it; continue; }
                it=list.erase(it);
            }
        }
        // Lock at a source boundary. Discard partially observed panels,
        // including new rosters born on that last calibration source.
        if (!tau2 && completed!=before) {
            tau2=threshold();
            if (tau2) for (auto& list:active) list.clear();
        }
    }
    void save(std::ostream& out) const {
        write(out,tau2); write(out,completed); count(out,calibration.size());
        for (const auto& rows:calibration) {
            count(out,rows.size());
            for (auto [score,ok]:rows) {
                write(out,u32(score)); write(out,u8(ok));
            }
        }
        for (const auto& list:active) {
            count(out,list.size());
            for (const auto& p:list) {
                p.rule.save(out); write(out,p.born); p.views.save(out);
            }
        }
    }
    void load(std::istream& in,const std::deque<Rule>& graph,u64 source) {
        calibration.clear();
        for (auto& list:active) list.clear();
        tau2=read<u32>(in); completed=read<u64>(in);
        auto m=sizeOf(in,capacity);
        ensure(m<=completed);
        while (m--) {
            auto n=sizeOf(in,4); ensure(n);
            auto& rows=calibration.emplace_back();
            while (n--) {
                auto value=read<u32>(in); auto ok=read<u8>(in);
                ensure(value<=65536 && ok<=1);
                rows.emplace_back(value,ok!=0);
            }
        }
        ensure(tau2==threshold());
        for (unsigned lane=0;lane<lanes;++lane) {
            auto n=sizeOf(in,perLane);
            while (n--) {
                Rule r=Rule::load(in,graph);
                ensure(r.owner/257==lane && available(r.owner) && !r.noisy &&
                       !r.retired && r.signal==missing && r.cells.size()>=10 && r.cells.size()<=16);
                u64 born=read<u64>(in);
                ensure(source>=born && source-born<=lifetime);
                Views v=Views::load(in);
                ensure(v.n==r.cells.size() && v.samples.empty() && !v.chosen.k);
                active[lane].push_back({std::move(r),born,std::move(v)});
            }
        }
    }
private:
    struct Panel { Rule rule; u64 born; Views views; };
    static constexpr unsigned perLane=8,lifetime=256,capacity=96;
    using Samples=std::vector<std::pair<unsigned,bool>>;
    std::array<std::vector<Panel>,lanes> active;
    std::deque<Samples> calibration;

    u32 threshold() const {
        if (calibration.size()<24) return 0;
        Samples all;
        unsigned positives=0;
        for (const auto& rows:calibration) for (auto row:rows) {
            all.push_back(row);
            positives+=row.second;
        }
        if (positives<20 || all.size()-positives<20) return 0;
        return noise::cutoff(all);
    }
};
} // namespace world::grow
