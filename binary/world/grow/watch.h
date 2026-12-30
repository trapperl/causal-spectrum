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
    // Call only between sources when the next series may revisit recordings.
    // Never let an earlier proposal and a repeat of its evidence meet as a
    // "fresh" reference. A sensor change also requires a new cutoff.
    void newSeries() {
        bump(stats.resets);
        stats.atReset=stats.eligible;
        stats.previous=tau2; // diagnostic only
        tau2=0;
        for (auto& list:active) {
            for (size_t i=0;i<list.size();++i) bump(stats.discarded);
            list.clear();
        }
        calibration.clear();
    }
    bool available(unsigned owner) const {
        if (owner>=contexts) return false;
        const auto& list=active[owner/257];
        if (list.size()>=perLane) return false;
        // Leave one place for a lane-wide roster. Rare previous-byte scopes
        // should never use up every chance to observe a frequent spelling.
        bool general=false;
        for (const auto& p:list) {
            if (p.rule.owner==owner) return false;
            general|=p.rule.owner%257==0;
        }
        return owner%257==0 || general || list.size()+1<perLane;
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
                            bump(stats.eligible);
                            if (calibration.size()==capacity) calibration.pop_front();
                            calibration.push_back(std::move(it->views.samples));
                        } else if (it->views.missingReference()) bump(stats.noReference);
                        else bump(stats.noPrefix);
                    } else if (it->views.chosen.k) {
                        // Use evidence to choose the grouping only. Keep the
                        // discovery counts, with a subsequent forward contest.
                        Rule& r=it->rule;
                        const auto& ids=it->views.chosen.ids;
                        ensure(ids.size()==r.cells.size());
                        for (size_t j=0;j<ids.size();++j) r.cells[j].id=u16(ids[j]);
                        r.rebuild();
                        r.noisy=true;
                        bump(stats.passed);
                        stage(std::move(r));
                    } else bump(stats.abstained);
                } else if (age>=coverageLimit && it->views.uncovered()) {
                    // No complete first view. Recycle the entire roster without
                    // interpreting missing support as evidence against a split.
                    bump(stats.uncovered);
                } else if (age<lifetime) { ++it; continue; }
                else if (it->views.inReference()) bump(stats.shortReference);
                else bump(stats.shortProposal);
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
    // The rolling counts are recoverable even from revision 1. Distinguish
    // them from circuit diagnostics measured only since revision 2.
    void report(std::ostream& out) const {
        const auto s=support();
        unsigned uncovered=0,proposal=0,reference=0;
        for (const auto& list:active) for (const auto& p:list) {
            if (p.views.uncovered()) ++uncovered;
            else if (p.views.inReference()) ++reference;
            else ++proposal;
        }
        out<<"noise_eligible_window "<<s.panels<<" positives "<<s.yes<<" negatives "<<s.no
           <<" need_panels "<<(tau2?0:shortfall(minPanels,s.panels))
           <<" need_positives "<<(tau2?0:shortfall(minLabels,s.yes))
           <<" need_negatives "<<(tau2?0:shortfall(minLabels,s.no))
           <<" pending_first_view "<<uncovered<<" pending_proposal "<<proposal
           <<" pending_reference "<<reference<<"\n"
           <<"noise_legacy_completed "<<stats.legacy<<" eligible_since_v2 "<<stats.eligible
           <<" missing_reference "<<stats.noReference<<" no_usable_prefix "<<stats.noPrefix
           <<" recycled_uncovered "<<stats.uncovered<<" expired_proposal "<<stats.shortProposal
           <<" expired_reference "<<stats.shortReference<<" live_passes "<<stats.passed
           <<" live_abstentions "<<stats.abstained<<" series_resets "<<stats.resets
           <<" discarded_panels "<<stats.discarded<<" previous_cutoff_x131072 "<<stats.previous<<"\n";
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
        for (auto v:{stats.legacy,stats.eligible,stats.noReference,stats.noPrefix,
                     stats.uncovered,stats.shortProposal,stats.shortReference,
                     stats.passed,stats.abstained,stats.resets,stats.discarded,
                     stats.atReset,stats.previous}) write(out,v);
    }
    void load(std::istream& in,const std::deque<Rule>& graph,u64 source,unsigned rev=2) {
        ensure(rev==1 || rev==2);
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
        for (unsigned lane=0;lane<lanes;++lane) {
            auto n=sizeOf(in,perLane);
            while (n--) {
                Rule r=Rule::load(in,graph);
                // A version 1 bank can still have all eight narrow slots.
                // Restore pending views in full. Apply reservation on new starts.
                for (const auto& p:active[lane]) ensure(p.rule.owner!=r.owner);
                ensure(r.owner/257==lane && !r.noisy &&
                       !r.retired && r.signal==missing && r.cells.size()>=10 && r.cells.size()<=16);
                u64 born=read<u64>(in);
                ensure(source>=born && source-born<=lifetime);
                Views v=Views::load(in);
                ensure(v.n==r.cells.size() && v.samples.empty() && !v.chosen.k);
                active[lane].push_back({std::move(r),born,std::move(v)});
            }
        }
        stats={};
        if (rev==1) stats.legacy=completed;
        else {
            for (auto p:{&stats.legacy,&stats.eligible,&stats.noReference,&stats.noPrefix,
                         &stats.uncovered,&stats.shortProposal,&stats.shortReference,
                         &stats.passed,&stats.abstained,&stats.resets,&stats.discarded,
                         &stats.atReset,&stats.previous}) *p=read<u64>(in);
            u64 remaining=completed;
            for (auto v:{stats.legacy,stats.eligible,stats.noReference,stats.noPrefix}) {
                ensure(v<=remaining);
                remaining-=v;
            }
            ensure(remaining==0 && stats.atReset<=stats.eligible);
            ensure(stats.resets || (!stats.atReset && !stats.discarded && !stats.previous));
            ensure(!stats.previous || (stats.previous<=131072 && stats.legacy+stats.atReset>=minPanels));
            auto recent=stats.eligible-stats.atReset;
            ensure(calibration.size()<=recent+(stats.resets?0:stats.legacy) &&
                   calibration.size()>=std::min<u64>(recent,capacity));
        }
        ensure(tau2==threshold());
    }
private:
    struct Panel { Rule rule; u64 born; Views views; };
    static constexpr unsigned perLane=8,lifetime=256,capacity=96;
    // A sixteenth vote per source fills both banks by the lifetime limit.
    // Allow twice that average interval to see any first view.
    static constexpr unsigned coverageLimit=2*lifetime/16,minPanels=24,minLabels=20;
    struct Diagnostics {
        u64 legacy=0,eligible=0,noReference=0,noPrefix=0;
        u64 uncovered=0,shortProposal=0,shortReference=0,passed=0,abstained=0;
        u64 resets=0,discarded=0,atReset=0,previous=0;
    } stats;
    using Samples=std::vector<std::pair<unsigned,bool>>;
    std::array<std::vector<Panel>,lanes> active;
    std::deque<Samples> calibration;

    struct Support { unsigned panels=0,yes=0,no=0; };
    static unsigned shortfall(unsigned need,unsigned have) {
        return have<need ? need-have : 0;
    }
    Support support() const {
        Support s;
        s.panels=unsigned(calibration.size());
        for (const auto& rows:calibration) for (auto row:rows)
            ++(row.second ? s.yes : s.no);
        return s;
    }
    u32 threshold() const {
        auto s=support();
        if (s.panels<minPanels || s.yes<minLabels || s.no<minLabels) return 0;
        Samples all;
        for (const auto& rows:calibration) all.insert(all.end(),rows.begin(),rows.end());
        return noise::cutoff(all);
    }
};
} // namespace world::grow
