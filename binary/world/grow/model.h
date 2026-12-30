#pragma once
#include "watch.h"
#include "monitor.h"
#include <memory>

namespace world::grow {
inline u32 loss(u32 q) { return (24u<<16)-world::log2q(q); }

struct Meter {
    u64 n=0,bits=0,uses=0,recursive=0,cross=0,shared=0;
    void record(u32 cost,bool active,bool deep,bool mixed,bool pooled) {
        ensure(bits<=UINT64_MAX-cost,"loss counter exhausted");
        bump(n); bits+=cost;
        uses+=active;recursive+=deep;cross+=mixed;shared+=pooled;
    }
    void save(std::ostream& o) const {
        for(auto v:{n,bits,uses,recursive,cross,shared}) write(o,v);
    }
    void load(std::istream& in) {
        for(auto p:{&n,&bits,&uses,&recursive,&cross,&shared}) *p=read<u64>(in);
        ensure(uses<=n && recursive<=uses && cross<=uses && shared<=uses);
    }
};

// Discovery only proposes. Later observations decide if a version can enter
// the graph. The challenger never trains on its own confirmation targets.
struct Trial {
    Rule r;
    u32 n=0,hits=0;
    struct Half { u64 old=0,next=0,separate=0; };
    Half halves[2]{};
    // A repeatable noisy group still may obscure a rare member. Preserve
    // its separate row and require positive support on later sources.
    struct Member { u32 n=0,pooled=0,direct=0; };
    std::array<Member,16> members{};
    u64 first=0,last=0,waitThrough=0;
    bool passes() const {
        u64 gain=0;
        for(auto& h:halves) {
            if(h.next>=h.old || (r.noisy && h.next>h.separate)) return false;
            gain+=h.old-h.next;
        }
        if(!first || last<=first) return false;
        if(r.noisy) {
            if(r.cells.size()>members.size()) return false;
            for(size_t i=0;i<r.cells.size();++i) {
                auto& m=members[i];
                if(!m.n || m.pooled>m.direct) return false;
            }
        }
        return n==window && hits>=8 && gain>=window*64;
    }
    void save(std::ostream& o) const {
        r.save(o);write(o,n);write(o,hits);
        for(auto& h:halves) {write(o,h.old);write(o,h.next);write(o,h.separate);}
        write(o,first);write(o,last);write(o,waitThrough);
        if(r.noisy) {
            for(auto& m:members) {write(o,m.n);write(o,m.pooled);write(o,m.direct);}
        }
    }
    void load(std::istream& in,const std::deque<Rule>& graph,unsigned rev,u64 source) {
        r=Rule::load(in,graph);
        n=read<u32>(in);hits=read<u32>(in);
        ensure(n<window && hits<=n && !r.retired && r.signal==missing);
        for(auto& h:halves) for(auto p:{&h.old,&h.next,&h.separate}) {
            *p=read<u64>(in);ensure(*p<=u64(window)*(24u<<16));
        }
        if(rev==2 || r.noisy) {
            first=read<u64>(in);last=read<u64>(in);
            ensure(first<=last && last<=source);
        }
        if(rev==2) {
            waitThrough=read<u64>(in);
            ensure(waitThrough<=source && (first!=0)==(hits!=0));
        }
        if(r.noisy) {
            ensure(r.cells.size()<=members.size());
            u32 seen=0;
            for(auto& m:members) {
                m.n=read<u32>(in);m.pooled=read<u32>(in);m.direct=read<u32>(in);
                ensure(m.n<=window && m.pooled<=m.n*(24u<<16) && m.direct<=m.n*(24u<<16));
                seen+=m.n;
            }
            ensure(seen==hits && first<=last);
        }
        if(rev==1) {
            // Retain the pending definition. Legacy partial losses cannot
            // establish that the two halves came from separate recordings.
            n=hits=0;halves[0]=halves[1]={};members={};
            first=last=0;waitThrough=source;
        }
    }
};
struct Slot {
    std::vector<u32> ids;
    u64 visits=0;
    Batch batch;
    std::unique_ptr<Trial> trial;
};

struct Plan {
    unsigned lane,owner[2];
    Paths::Path path;
    struct Fire {u32 id; int cell;};
    std::array<Fire,4*perContext> fires;
    unsigned used=0;
    const Row* rows[2]{};
    const Row* backup[2]{};
    int selected[2]{-1,-1};
    bool shared[2]{};
    Law law;
};

// A deterministic permutation for rotating probes. It never sees the target.
inline u64 mix(u64 z) {
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;
    z=(z^(z>>27))*0x94d049bb133111ebull;
    return z^(z>>31);
}

struct Model {
    static constexpr u64 graphLimit=2048*MiB;
    History h;
    Paths paths;
    std::deque<Rule> graph;
    std::vector<Monitor> monitors;
    // Additional observation-only slots keep a suspended map's signal
    // available to its children without taking a forecasting slot.
    bool room(const Slot& s) const {
        if(s.ids.size()<perContext) return true;
        if(s.ids.size()>=2*perContext) return false;
        unsigned active=0;
        for(auto i:s.ids) active+=!monitors[i].suspended;
        return active<perContext;
    }
    std::vector<Slot> slots=std::vector<Slot>(contexts);
    // Which raw sources support a version, including via other versions.
    std::vector<unsigned> sources;
    std::array<u32,lanes> recent{}; // most recent usable firing, one-based
    Bank bank;
    u64 charged=0,source=0,rejected=0,retired=0,denied=0;
    bool open=false;
    std::array<Meter,4> training{}, sinceUpgrade{}, rawSinceUpgrade{};
    u64 restarted=0;
    unsigned revision=2;
    u16 value(Field f) const {
        u16 x=f.source==4?graph[f.index].signal:h.rings[f.source].lag(f.index);
        if(x==missing || !f.op) return x;
        if(f.op<=8) return (x>>(f.op-1))&1;
        return x>>(f.op-8);
    }
    u64 key(const Rule& r) const {
        u64 k=0;
        for(auto& f:r.input) {
            auto x=value(f);
            if(x==missing) return absentKey;
            k=(k<<16)|x;
        }
        return k;
    }
    bool live(const Rule& r) const {
        for(auto& f:r.input) if(f.source==4 && graph[f.index].retired) return false;
        return !r.retired;
    }
    // Definition numbers never change meaning. Load reconstructs only indexes.
    void append(Rule r,Monitor m={}) {
        auto& ids=slots[r.owner].ids;
        ensure((r.retired||(m.suspended?ids.size()<2*perContext:room(slots[r.owner]))) &&
               charged+r.charge()<=graphLimit &&
               graph.size()<maxRules);
        unsigned mask=1u<<channel(r.owner/257);
        for(auto& f:r.input) mask|=f.source==4?sources[f.index]:(1u<<f.source);
        sources.push_back(mask);monitors.push_back(m);
        charged+=r.charge();
        if(!r.retired) ids.push_back(u32(graph.size()));
        graph.push_back(std::move(r));
    }
    void stage(Rule r) {
        auto& s=slots[r.owner];
        if(!live(r)||!room(s)||r.pooled.size()<2) return;
        if(s.trial) bump(rejected);
        s.batch.sites.clear();
        s.trial=std::make_unique<Trial>();
        s.trial->r=std::move(r);s.trial->waitThrough=source;
    }
private:
    Plan plan(unsigned c,bool score) const {
        Plan p{};
        p.lane=h.lane(c);
        if(score) p.path=paths.find(p.lane,h);
        auto prev=h.rings[c].lag(1);
        p.owner[0]=p.lane*257;
        p.owner[1]=prev==missing?contexts:p.owner[0]+prev+1;
        for(unsigned j=0;j<2 && p.owner[j]!=contexts;++j) {
            for(auto id:slots[p.owner[j]].ids) {
                auto& r=graph[id];
                if(r.retired) continue;
                int ix=r.lookup(key(r));
                p.fires[p.used++]={id,ix};
                if(score && ix>=0 && !monitors[id].suspended) {
                    p.backup[j]=p.rows[j];
                    p.rows[j]=r.prediction(ix);p.selected[j]=int(id);
                    p.shared[j]=r.shared(ix);
                }
            }
        }
        if(score) p.law=paths.law(p.lane,p.path,p.rows[0],p.rows[1]);
        return p;
    }
public:
    Plan prepare(unsigned c) const {return plan(c,true);}
    // A visible prefix needs exactly the same causal history and signals
    // as a scored, frozen step. No distribution or loss is needed for it.
    void condition(unsigned c,u8 b) {
        ensure(open,"observation outside source");
        advance(plan(c,false),b,false);
    }
    void choose(Slot& s,unsigned owner,u32 stride) {
        // No corpus vocabulary or modality feature list. Roll a bounded set
        // of causal byte addresses, projections, and previously learned names.
        auto& fields=s.batch.fields;
        const unsigned lane=owner/257;
        const u8 c=u8(channel(lane));
        u64 seed=s.visits+(u64(owner)<<48);
        auto roll=[&](){seed+=0x9e3779b97f4a7c15ull;return mix(seed);};
        auto offset=[&](u8 src)->u32 {
            const auto span=std::min<u64>(history,std::max<u64>(16,h.rings[src].seen));
            return u32(1+roll()%span);
        };
        fields[0]={1,c};fields[1]={2,c};fields[2]={3,c};
        fields[3]={stride>3&&stride<=history?stride:4,c};
        fields[4]={1u<<unsigned(roll()%17),c};fields[5]={offset(c),c};
        for(unsigned i=0;i<3;++i) {
            auto other=u8((c+1+i)%4);
            fields[6+i]={1,other};
            fields[9+i]={offset(other),other,u8(roll()%16)};
        }
        for(unsigned i=12;i<width;++i)
            fields[i]={u32(1+roll()%8),c,u8(1+roll()%15)};
        unsigned pos=width;
        auto take=[&](u32 id) {
            if(pos<=12||!id||graph[id-1].retired) return;
            Field f{id-1,4};
            if(std::find(fields.begin()+pos,fields.end(),f)==fields.end())
                fields[--pos]=f;
        };
        if(!s.ids.empty()) take(s.ids.back()+1);
        take(recent[lane]);
        auto start=roll()%lanes;
        for(unsigned i=0;i<lanes;++i) take(recent[(start+i)%lanes]);
        if(!graph.empty()) take(u32(1+roll()%graph.size()));
    }
    void collect(unsigned owner,u32 stride,u8 b) {
        auto& s=slots[owner];
        auto& d=s.batch;
        if(d.sites.empty()) choose(s,owner,stride);
        Sample a;
        for(unsigned i=0;i<width;++i) a.x[i]=value(d.fields[i]);
        a.y=b;d.sites.push_back(a);
        if(d.sites.size()<window) return;
        auto [best,profile]=d.search();
        if(profile.mask && bank.available(owner)) {
            Rule roster=d.fit(profile.mask,owner,graph,true);
            if(live(roster)) bank.start(std::move(roster),source);
        }
        if(best.mask) stage(d.fit(best.mask,owner,graph,false));
        d.sites.clear();
    }
    void confirm(unsigned j,const Plan& p,u8 b,u32 old) {
        auto& s=slots[p.owner[j]];
        auto& t=*s.trial;
        int ix=t.r.lookup(key(t.r));
        auto& half=t.halves[t.n/(window/2)];
        auto cost=[&](const Row* a) {
            if(!a) return old;
            auto l=paths.law(p.lane,p.path,j?p.rows[0]:a,j?a:p.rows[1]);
            return loss(l.mass(b));
        };
        half.old+=old;
        auto pooled=cost(t.r.prediction(ix));
        auto separate=cost(ix<0?nullptr:&t.r.cells[ix].raw);
        half.next+=pooled;
        half.separate+=separate;
        if(t.r.noisy && ix>=0) {
            auto& m=t.members.at(ix);
            ++m.n;m.pooled+=pooled;m.direct+=separate;
        }
        if(ix>=0) {
            if(!t.first) t.first=source;
            t.last=source;++t.hits;
        }
        ++t.n;
        if(t.n==window/2) t.waitThrough=source;
        if(t.n==window) {
            if(t.passes() && live(t.r)) {
                if(graph.size()<maxRules && charged+t.r.charge()<=graphLimit) append(std::move(t.r));
                else bump(denied);
            } else bump(rejected);
            s.trial.reset();
        }
    }
    // A contradicted deterministic identification is withdrawn, along with
    // all names that depend on it. Topological order makes one pass sufficient.
    void withdraw(u32 id) {
        for(unsigned i=id;i<graph.size();++i) {
            auto& r=graph[i];
            if(!r.retired && (i==id||!live(r))) {
                r.retired=true;r.signal=missing;bump(retired);
                auto& ids=slots[r.owner].ids;
                ids.erase(std::remove(ids.begin(),ids.end(),i),ids.end());
            }
        }
        for(auto& v:recent) if(v && graph[v-1].retired) v=0;
    }
    void step(const Plan& p,u8 b,u32 stride,bool learn,Meter& meter) {
        ensure(open,"observation outside source");
        const u32 old=loss(p.law.mass(b));
        const auto c=channel(p.lane);
        bool active=false,deep=false,cross=false;
        for(int i:p.selected) if(i>=0) {
            active=true;deep|=graph[i].depth>1;cross|=sources[i]!=(1u<<c);
        }
        meter.record(old,active,deep,cross,p.shared[0]||p.shared[1]);
        if(learn) {
            auto raw=loss(paths.law(p.lane,p.path,nullptr,nullptr).mass(b));
            sinceUpgrade[c].record(old,active,deep,cross,p.shared[0]||p.shared[1]);
            rawSinceUpgrade[c].record(raw,false,false,false,false);
            // Omit one scope at a time. Never change an operand or let the
            // target update a row before both forecasts have been measured.
            for(unsigned j=0;j<2;++j) if(p.selected[j]>=0) {
                auto other=p.rows[1-j];
                auto omitted=other?loss(paths.law(p.lane,p.path,other,nullptr).mass(b)):raw;
                auto fallback=omitted;
                if(auto prior=p.backup[j])
                    fallback=loss(paths.law(p.lane,p.path,j?other:prior,j?prior:other).mass(b));
                monitors[p.selected[j]].observe(source,old,omitted,fallback);
            }
            bank.observe(p.lane,p.owner[1],b,source,[&](const Rule& r){return key(r);});
            for(unsigned j=0;j<2 && p.owner[j]!=contexts;++j) {
                auto& s=slots[p.owner[j]];
                bump(s.visits);
                if(!room(s)) continue;
                if(s.trial) {
                    auto& r=s.trial->r;
                    if(!live(r) || r.contradicts(r.lookup(key(r)),b)) {
                        bump(rejected);s.trial.reset();continue;
                    }
                    if(source<=s.trial->waitThrough) continue;
                }
                // Only the proposal/confirmation clock thins out. Every byte
                // has already been predicted and will update its raw path.
                auto period=1+std::min<u64>(63,s.visits/4096);
                if(period>1 && mix(s.visits^(u64(p.owner[j])<<40))%period) continue;
                if(s.trial) confirm(j,p,b,old);
                else collect(p.owner[j],stride,b);
            }
            paths.add(p.path,p.lane,b);
        }
        advance(p,b,learn);
    }
private:
    void advance(const Plan& p,u8 b,bool learn) {
        // Simultaneous read of old registers, then write new ones. No rule
        // reads a signal caused by the byte it is currently trying to predict.
        for(unsigned k=0;k<p.used;++k) {
            auto [id,ix]=p.fires[k];
            auto& r=graph[id];
            if(r.retired) continue;
            r.signal=ix<0?missing:r.cells[ix].id;
            if(ix<0) continue;
            if(learn && r.contradicts(ix,b)) {
                withdraw(id);continue;
            }
            recent[p.lane]=id+1;
        }
        h.accept(channel(p.lane),b);
    }
public:
    void reset() {
        h.clear();recent.fill(0);
        for(auto& r:graph) r.signal=missing;
    }
    void end(bool learn) {
        ensure(open,"end outside source");
        if(learn) {
            for(auto& m:monitors) m.close();
            bank.finish(source,[&](Rule r){stage(std::move(r));});
        }
        open=false;reset();
    }
    void begin(bool learn) {
        if(open) end(learn);
        if(learn) bump(source);
        open=true;
    }
    // Deliberate boundary between observation series that can share source
    // identities. Never carry an unfinished panel, proposal or partial vote
    // into a re-encoding. Keep paths, definitions and completed decisions.
    void newSeries() {
        ensure(!open,"new series requires a closed checkpoint");
        bank.newSeries();
        for(auto& s:slots) {
            if(s.trial) {bump(rejected);s.trial.reset();}
            s.batch.sites.clear();
        }
        for(auto& m:monitors) if(!m.suspended)
            m.hits=m.with=m.without=m.fallback=m.last=m.recordings=0;
    }
    void save(std::ostream& o) const {
        for(auto v:{source,rejected,retired,denied}) write(o,v);
        write(o,u8(open));
        for(auto& m:training) m.save(o);
        h.save(o);paths.save(o);
        count(o,graph.size());
        for(size_t i=0;i<graph.size();++i) {graph[i].save(o);monitors[i].save(o);}
        for(auto i:recent) write(o,i);
        for(auto& s:slots) {
            write(o,s.visits);s.batch.save(o);write(o,u8(bool(s.trial)));
            if(s.trial) s.trial->save(o);
        }
        bank.save(o);
        write(o,restarted);
        for(auto& m:sinceUpgrade) m.save(o);
        for(auto& m:rawSinceUpgrade) m.save(o);
    }
    void load(std::istream& in,unsigned rev=2) {
        ensure(rev==1 || rev==2);
        revision=rev;
        ensure(!source && graph.empty() && paths.nodes.empty());
        for(auto p:{&source,&rejected,&retired,&denied}) *p=read<u64>(in);
        auto flag=[&](){auto x=read<u8>(in);ensure(x<=1);return x!=0;};
        open=flag();ensure(!open||source);
        for(auto& m:training) m.load(in);
        h.load(in);paths.load(in,rev);
        if(!open) for(auto& ring:h.rings) ensure(!ring.seen);
        u64 dead=0;
        auto n=sizeOf(in,maxRules);
        while(n--) {
            auto r=Rule::load(in,graph);
            ensure(r.retired? r.signal==missing:live(r));
            ensure(open || r.signal==missing);
            dead+=r.retired;
            auto m=rev==2?Monitor::load(in,source):Monitor{};
            append(std::move(r),m);
        }
        ensure(dead==retired);
        for(auto& i:recent) {
            i=read<u32>(in);
            ensure(i<=graph.size() && (!i || (open && !graph[i-1].retired)));
        }
        for(unsigned j=0;j<contexts;++j) {
            auto& s=slots[j];
            s.visits=read<u64>(in);s.batch.load(in,graph.size());
            if(flag()) {
                s.trial=std::make_unique<Trial>();
                s.trial->load(in,graph,rev,source);
                if(rev==1) bump(restarted);
                ensure(s.trial->r.owner==j && room(s) && s.batch.sites.empty());
            }
        }
        bank.load(in,graph,source,rev);
        if(rev==2) {
            restarted=read<u64>(in);ensure(restarted<=contexts);
            for(auto& m:sinceUpgrade) m.load(in);
            for(auto& m:rawSinceUpgrade) m.load(in);
            for(unsigned i=0;i<4;++i)
                ensure(sinceUpgrade[i].n==rawSinceUpgrade[i].n &&
                       sinceUpgrade[i].n<=training[i].n);
        }
    }
};
} // namespace world::grow
