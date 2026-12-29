#pragma once
#include "parts.h"
#include "discover.h"
#include "roles.h"
#include "relation.h"
#include "edits.h"
#include "recall.h"
#include "ahead.h"
#include "events.h"
#include "transfer.h"
#include "language.h"
#include "distilled.h"
#include <fstream>
#include <cstdio>

namespace world {
// The byte is observed exactly once. Alternative factorizations of its
// law compete by realized likelihood. They are never independent votes.
enum Route { BASE, LOCAL, PART, WALK, EXACT, COARSE, MEMORY, CHANGE, ROUTES };
inline constexpr const char* routeName[ROUTES]={
    "base","literal","phrase","walk","exact","coarse","memory","change"
};
struct Forecast {
    std::array<Dist,ROUTES> law;
    std::array<uint32_t,ROUTES> weight;
    Dist q{};
    Dist basic{};
    Dist beforeRecall{};
    Recall::Read recall;
    Edits::Address address;
    Edits::Effect edit;
    bool protectedRead=false;
    uint32_t relationWeight=0;
    uint32_t phrase=0, donor=0;
    uint64_t exact=0, coarse=0;
};
struct Gate {
    std::array<uint32_t,ROUTES> w;
    Gate(){ w.fill(UNIT/ROUTES); }
    // A changed definition cannot spend the vote earned by its predecessor.
    void renewMemory() {
        constexpr uint32_t share=UNIT/ROUTES;
        uint64_t other=UNIT-w[MEMORY],rem=0;
        if(!other) { w.fill(share); return; }
        for(unsigned j=0;j<ROUTES;++j) if(j!=MEMORY) {
            auto v=uint64_t(w[j])*(UNIT-share)+rem;
            w[j]=uint32_t(v/other);
            rem=v%other;
        }
        w[MEMORY]=share;
    }
    void reward(const Forecast& f,uint8_t b) {
        // Fixed-share Bayesian update, with 1/128 of the prior restored
        // after each step. Zero likelihood on an alternative is allowed.
        std::array<uint64_t,ROUTES> a{};
        uint64_t sum=0;
        for(unsigned j=0;j<ROUTES;++j) {
            a[j]=uint64_t(w[j])*f.law[j][b];
            sum+=a[j];
        }
        if(!sum) { w.fill(UNIT/ROUTES); return; }
        uint64_t rem=0;
        for(unsigned j=0;j<ROUTES;++j) {
            auto n=__uint128_t(a[j])*(UNIT-UNIT/128)+rem;
            w[j]=uint32_t(n/sum)+UNIT/(128*ROUTES);
            rem=uint64_t(n%sum);
        }
    }
};

class Model {
    State live;
    Parts parts;
    Roles roles;
    Edits edits;
    Recall recall;
    Ahead future;
    Events hierarchy;
    std::array<Transfer,3> links;
    uint64_t transferBytes=0;
    Language language;
    Distilled distilled;
    Recall::Mode readMode=Recall::Both; // query override, never part of the checkpoint
    Rows exactRows,coarseRows;
    std::array<Gate,257> gate;
    std::array<Discovery,257> probes;
    // Stationary changes share one table across all occurrences of a
    // command byte, whatever the absolute value before that command.
    std::array<Row,257> changes;
    std::map<uint16_t,Relation> transforms;
    static uint16_t pairKey(const State& s) { return uint16_t((s.lag(1)<<8)|s.lag(0)); }
    uint64_t seen=0, nextBuild=256;
    static constexpr uint32_t roleLimit=8192;
    static uint64_t key(uint32_t role,uint16_t b) {
        return role?(uint64_t(role)<<8)|b:0;
    }
    static Dist consult(const Rows& table,uint64_t k,const Dist& back) {
        auto it=table.find(k);
        return it==table.end()?back:it->second.law(back);
    }
public:
    uint64_t observations() const { return seen; }
    uint64_t recallExamples() const { return recall.observations(); }
    uint64_t aheadBlocks() const { return future.blocks(); }
    const Language& english() const { return language; }
    const Distilled& student() const {return distilled;}
    void distill(std::istream& input,std::istream* codes=nullptr,bool walk=true) {
        if(!language.lessons()) throw std::invalid_argument("need a taught world checkpoint");
        if(distilled.ready()) throw std::invalid_argument("refit from V6 or remove the previous reader");
        distilled=Distilled::fit(input,codes,walk);
    }
    void removeStudent() {distilled=Distilled{};}
    Language::Answer ask(const std::string& passage,const std::string& question,bool old=false) const {
        auto read=[&](const std::string& s) {
            if(old || !distilled.ready()) return language.ask(s,question);
            // Keep V6's own high-confidence route precedence. A route
            // input limit must not disable the longer passage reader.
            try {
                auto r=language.route(s,question);
                if(r.score>=900) return r;
            } catch(const std::length_error&) {}
            return distilled.ask(s,question);
        };
        if(passage!="-") return read(passage);
        std::string recent;
        unsigned length=unsigned(std::min<uint64_t>(live.n,live.ring.size()));
        for(unsigned j=length;j;--j) recent+=char(live.lag(j-1));
        return read(recent);
    }
    // The same observations train both the original stream and the
    // variable-binding read. The lesson ID is deliberately excluded.
    void teach(const std::string& passage,const std::string& question,const std::string& answer) {
        language.teach(passage,question,answer);
        for(unsigned char b:passage+"\nQ: "+question+"\nA: "+answer+"\n\n") learn(b);
    }
    uint64_t roleBytes() const { return transferBytes; }
    const Transfer& modelRoles(unsigned level) const { return links.at(level); }
    uint16_t wordId(unsigned level,const Bytes& x) const { return hierarchy.wordId(level,x); }
    Transfer::Read transfer(const State& s,unsigned level,unsigned prefix=absent) const {
        return links.at(level).read(Transfer::spelling(s,level),prefix);
    }
    static Dist integrate(const Dist& original,const Transfer::Read& r,unsigned method=3) {
        if(!r.role || *std::max_element(original.begin(),original.end())>=UNIT/2)
            return original;
        const auto& add=r.law.at(method);
        return apportion(2*UNIT,[&](unsigned b){return original[b]+add[b];});
    }
    // Only transport the change in odds attributable to grouping. Protect
    // a majority forecast and cap the raw likelihood ratio in both directions.
    static Dist adjust(const Dist& original,const Transfer::Read& r,unsigned method=3) {
        if(!r.role || *std::max_element(original.begin(),original.end())>=UNIT/2 ||
           r.law.at(method)==r.law[0]) return original;
        std::array<uint64_t,256> mass{};
        uint64_t sum=0;
        for(unsigned i=0;i<256;++i) {
            uint64_t ratio=(uint64_t(r.law[method][i])<<16)/r.law[0][i];
            mass[i]=uint64_t(original[i])*std::clamp<uint64_t>(ratio,32768,131072);
            sum+=mass[i];
        }
        return apportion(sum,[&](unsigned i){return mass[i];},true);
    }
    // One policy for an uninterrupted byte stream. Both the closure and
    // the following byte still have the full event available in the ring.
    unsigned activeLevel(const State& s) const {
        for(unsigned i=3;i>0;--i)
            if(s.events[i-1].id && s.events[i-1].age<=1 &&
               links[i-1].observations()>RoleTree::sample) return i;
        return 0;
    }
    Transfer::Read activeRead(const State& s) const {
        unsigned level=activeLevel(s);
        if(!level) return {};
        return transfer(s,level-1,s.events[level-1].age?s.lag(0):absent);
    }
    // The first development stream favored a protected equal mixture.
    // Keep ratio correction as a separately scored comparison.
    Dist predict(const State& s) const { return integrate(forecast(s),activeRead(s)); }
    uint64_t eventBytes() const { return hierarchy.bytes(); }
    // Complete a partial interval, then the next three, on an isolated
    // branch. The end of each string is itself a prediction. This path
    // can emit a spelling that has no entry in the event dictionary.
    std::array<Bytes,3> composeEvents(State s,unsigned level) const {
        std::array<Bytes,3> out;
        auto& mark=s.events.at(level);
        Bytes word;
        for(unsigned k=mark.age;k;--k) word.push_back(uint8_t(s.lag(k-1)));
        for(unsigned i=1,j=0;i<=4;++i) {
            do {
                const auto law=forecast(s);
                auto b=uint8_t(std::max_element(law.begin(),law.end())-law.begin());
                word.push_back(b);
                advance(s,b);
            } while(mark.age);
            if(i==(1u<<j)) out[j++]=word;
            word.clear();
        }
        return out;
    }
    std::string eventsText(const State& s) const {
        std::ostringstream out;
        out<<hierarchy.describe(s,parts);
        static constexpr char hex[]="0123456789abcdef";
        for(unsigned level=0;level<s.events.size();++level) {
            auto assembled=composeEvents(s,level);
            out<<" | level="<<level+1;
            for(unsigned j=0;j<assembled.size();++j) {
                out<<" assembled"<<(1u<<j)<<"=";
                for(auto b:assembled[j]) out<<hex[b>>4]<<hex[b&15];
            }
        }
        return out.str();
    }
    uint32_t eventGuess(unsigned level,uint32_t id,unsigned j) const {
        return hierarchy.guess(level,id,j);
    }
    uint32_t wordGuess(unsigned level,uint32_t id,unsigned j) const {
        return hierarchy.wordGuess(level,id,j);
    }
    const Bytes& eventWord(unsigned level,unsigned id) const { return hierarchy.word(level,id); }
    Events::Laws far(const State& s,int mode=0) const { return hierarchy.forecast(s,parts,mode); }
    Events::Laws greedyFar(State s) const {
        Events::Laws rollout;
        for(unsigned h=1,j=0;h<=64;++h) {
            auto q=forecast(s);
            if(h==(16u<<j)) rollout[j++]=q;
            if(h<64) advance(s,uint8_t(std::max_element(q.begin(),q.end())-q.begin()));
        }
        return rollout;
    }
    // An optional read. Both laws are positive and normalized. Cumulative
    // rounding of their mean keeps every byte at least half of either mass.
    static Events::Laws blend(const Events::Laws& a,const Events::Laws& b) {
        Events::Laws out;
        for(unsigned j=0;j<out.size();++j)
            out[j]=apportion(2*UNIT,[&](unsigned i){return a[j][i]+b[j][i];});
        return out;
    }
    Bytes witness(const State& s) const { return future.witness(s.part,parts); }
    void useRecall(bool on) { readMode=on?Recall::Both:Recall::Plain; }
    void useRecall(Recall::Mode mode) { readMode=mode; }
    const State& state() const { return live; }
    State start() const { return State{}; }
    void boundary() { live=start(); future.reset(); hierarchy.reset(); }
    const Parts& dictionary() const { return parts; }
    const Roles& classes() const { return roles; }
    const Edits& editRules() const { return edits; }
    const Discovery& discovery(unsigned b) const { return probes.at(b); }
    const Gate& weights(unsigned b) const { return gate.at(b); }
    const Relation* relation(const State& s) const {
        if(s.n<2) return nullptr;
        auto i=transforms.find(pairKey(s));
        return i==transforms.end()?nullptr:&i->second;
    }
    size_t relations() const {
        return std::count_if(transforms.begin(),transforms.end(),[](auto& r){ return r.second.delay()!=0; });
    }

    void advance(State& s,uint8_t b) const {
        s.accept(b,parts.follow(s.part,b));
        hierarchy.advance(s,parts);
    }
    State continued(State s,const Bytes& prefix) const {
        for(auto b:prefix) advance(s,b);
        return s;
    }
    // A sufficient congruence for the frozen next-byte chain used in plan.
    // Do not reuse for event queries, which also need the event stack.
    // Keep every register that
    // any active rule can still ask about, even if it isn't read now.
    // New training can make previously unused registers relevant again.
    std::vector<unsigned> retained() const {
        std::array<bool,256> active{};
        for(auto& d:probes) if(d.enabled()) {
            auto& v=d.variable();
            if(v.origin>=64 && v.origin<v.none) active[v.origin-64]=true;
            for(unsigned i=0;i<v.arity;++i)
                if(v.fields[i]>=64) active[v.fields[i]-64]=true;
        }
        std::vector<unsigned> ids;
        for(unsigned i=0;i<256;++i) if(active[i]) ids.push_back(i);
        return ids;
    }
    std::vector<uint32_t> residual(const State& s,const std::vector<unsigned>& ids) const {
        uint32_t prev=parts.within(s.previous,roleLimit);
        std::vector<uint32_t> k;
        k.reserve(4+s.ring.size()+ids.size());
        k.push_back(s.part);
        k.push_back(roles.exact(prev)); k.push_back(roles.coarse(prev));
        auto n=unsigned(std::min<uint64_t>(s.n,s.ring.size()));
        k.push_back(n);
        for(unsigned j=0;j<n;++j) k.push_back(s.lag(j));
        for(unsigned i:ids) k.push_back(s.after.at(i));
        return k;
    }
    // A read-only query, including all hypothetical rollouts.
    Forecast explain(const State& s) const {
        Forecast f;
        auto& p=f.law;
        const unsigned prompt=s.lag(0);
        f.weight=gate[prompt].w;
        p[BASE]=parts.row(0).law(uniform(),0,16);
        p[LOCAL]=prompt<256?parts.row(prompt+1).law(p[BASE]):p[BASE];
        f.phrase=parts.best(s.part);
        p[PART]=p[LOCAL];
        if(f.phrase>256) {
            auto k=parts.best(parts.shorter(f.phrase));
            if(k>256) p[PART]=parts.row(k).law(p[LOCAL]);
            p[PART]=parts.row(f.phrase).law(p[PART],0,2);
        }
        f.donor=parts.within(s.part,roleLimit);
        while(f.donor && !roles.support(f.donor)) f.donor=parts.shorter(f.donor);
        p[WALK]=f.donor?roles.walk(f.donor):p[LOCAL];

        // A learned role of the preceding part interacted with the last
        // byte. The latter can be a command, a pixel or ordinary text.
        uint32_t from=parts.within(s.previous,roleLimit);
        f.exact=key(roles.exact(from),prompt);
        f.coarse=key(roles.coarse(from),prompt);
        p[EXACT]=consult(exactRows,f.exact,p[LOCAL]);
        p[COARSE]=consult(coarseRows,f.coarse,p[LOCAL]);
        auto& d=probes[prompt];
        const Row* row=d.lookup(s);
        p[MEMORY]=row?row->law(p[LOCAL],d.variable().offset(s),2):p[LOCAL];
        p[CHANGE]=s.n>=2?changes[prompt].law(p[LOCAL],s.lag(1)):p[LOCAL];
        // All components sum to UNIT. One unit per byte reserves literal
        // support so a new byte always has a finite loss.
        f.q=apportion(uint64_t(UNIT)*UNIT,[&](unsigned b) {
            uint64_t z=0;
            for(int i=0;i<ROUTES;++i) z+=uint64_t(p[i][b])*f.weight[i];
            return z;
        },true);
        f.basic=f.q;
        if(auto r=relation(s); r && r->usable(s)) {
            auto shifted=r->predict(s,f.basic);
            uint32_t w=f.relationWeight=r->trust();
            f.q=apportion(uint64_t(UNIT)*UNIT,[&](unsigned i) {
                return uint64_t(w)*shifted[i]+uint64_t(UNIT-w)*f.basic[i];
            },true);
        }
        // Keep CSWORLD1 inference unchanged until online calibration begins.
        f.address=edits.locate(s,recall.observations()!=0);
        f.edit=edits.forecast(s,f.address);
        f.edit.apply(f.q);
        f.beforeRecall=f.q;
        if(s.n) {
            f.recall=Recall::readout(s,f.q);
            // The add-on has no authority to rewrite a working edit or
            // a strongly selected delay. Still score every challenger in
            // shadow so the ablations share the same calibration table.
            f.protectedRead=readMode!=Recall::Unguarded &&
                ((f.edit.n>=8 && f.edit.hits>f.edit.n/2) || f.relationWeight>=7u*UNIT/8);
            if(!f.protectedRead) f.recall.mix=recall.choose(f.recall,readMode);
            f.q=Recall::combine(f.beforeRecall,f.recall,readMode);
        }
        return f;
    }
    Dist forecast(const State& s) const { return explain(s).q; }
    Dist forecast() const { return forecast(live); }

    Ahead::Laws ahead(const State& s) const {
        auto f=explain(s);
        auto out=future.predict(s,parts,f.q);
        if(f.address.period)
            for(unsigned skip=1;skip<out.size();++skip)
                edits.forecast(s,f.address,skip).apply(out[skip]);
        return out;
    }

    // Return the actual pre-observation mass, never the refitted answer.
    uint32_t learn(uint8_t b) {
        if(seen>=((uint64_t(1)<<40)-1)) throw std::length_error("stream limit");
        auto f=explain(live);
        for(unsigned l=0;l<links.size();++l) links[l].observe(live,l,b);
        ++transferBytes;
        future.observe(live,parts,b);
        if(live.n) recall.observe(f.beforeRecall,f.recall,b);
        edits.learn(live,f.address,b);
        unsigned prompt=live.lag(0);
        gate[prompt].reward(f,b);
        if(f.exact) exactRows[f.exact].add(b);
        if(f.coarse) coarseRows[f.coarse].add(b);
        if(live.n>=2) {
            transforms[pairKey(live)].learn(live,b,f.basic);
            changes[prompt].add(uint8_t(b-live.lag(1)));
            // The part before the last observation now has a complete
            // measured two-byte continuation. Never count an imagined one.
            roles.add(parts.within(live.previous,roleLimit),uint8_t(prompt),b);
        }
        auto old=probes[prompt].variable();
        probes[prompt].observe(live,b);
        if(!(probes[prompt].variable()==old)) gate[prompt].renewMemory();
        auto k=parts.learn(live.part,b);
        live.accept(b,k);
        hierarchy.learn(live,parts);
        if(++seen==nextBuild) {
            roles.rebuild();
            nextBuild+=std::min<uint64_t>(nextBuild,65536);
        }
        return f.q[b];
    }

    // Portable, materialized model. Includes active memory, counts,
    // unfinished proposal batches and the exact phase of online updates.
    // No access to training files and no replay needed to resume.
    void save(std::ostream& out,bool baseOnly=false,bool withFuture=true,bool withEvents=true,bool withTransfer=true) const {
        const bool multi=!baseOnly && withFuture && future.observations()!=0;
        const bool events=multi && withEvents && eventBytes()!=0;
        const bool extended=!baseOnly && recall.observations()!=0;
        bool layer=events && withTransfer && transferBytes;
        bool taught=layer && language.lessons();
        out.write(taught && distilled.ready()?"CSWORLD7":taught?"CSWORLD6":layer?"CSWORLD5":events?"CSWORLD4":multi?"CSWORLD3":extended?"CSWORLD2":"CSWORLD1",8);
        write(out,seen); write(out,nextBuild); live.save(out);
        parts.save(out); roles.save(out); edits.save(out);
        saveRows(out,exactRows); saveRows(out,coarseRows);
        for(auto& g:gate) for(auto w:g.w) write(out,w);
        for(auto& p:probes) p.save(out);
        for(auto& r:changes) r.save(out);
        count(out,transforms.size());
        for(auto& e:transforms) { write(out,e.first); e.second.save(out); }
        if(extended || multi) recall.save(out);
        if(multi) future.save(out);
        if(events) hierarchy.save(out,live);
        if(layer) {
            write(out,transferBytes);
            for(auto& t:links) t.save(out);
        }
        if(taught) language.save(out);
        if(taught && distilled.ready()) distilled.save(out);
        out.write("done",4);
        if(!out) throw std::runtime_error("write failed");
    }
    static Model load(std::istream& in) {
        char sig[8];
        if(!in.read(sig,8) || std::string(sig,7)!="CSWORLD" || sig[7]<'1' || sig[7]>'7')
            throw std::runtime_error("expected a world model");
        bool extended=sig[7]>='2',multi=sig[7]>='3';
        Model m;
        m.seen=read<uint64_t>(in);
        m.nextBuild=read<uint64_t>(in);
        m.live=State::load(in);
        m.parts=Parts::load(in);
        auto& s=m.live;
        if(m.seen>=(uint64_t(1)<<40) || m.nextBuild<=m.seen ||
           m.nextBuild-m.seen>65536 || s.n>m.seen ||
           s.part>=m.parts.size() || s.previous>=m.parts.size() ||
           (s.part==0)!=(s.n==0) || (s.previous==0)!=(s.n<2))
            throw std::runtime_error("invalid clock or live phrase");
        m.roles=Roles::load(in);
        m.edits=Edits::load(in);
        m.exactRows=loadRows(in); m.coarseRows=loadRows(in);
        for(auto& g:m.gate) {
            uint64_t sum=0;
            for(auto& w:g.w) { w=read<uint32_t>(in); sum+=w; }
            if(sum!=UNIT) throw std::runtime_error("bad mixture");
        }
        for(auto& p:m.probes) p=Discovery::load(in);
        for(auto& r:m.changes) r=Row::load(in);
        size_t entries=sizeOf(in,65536);
        while(entries--) {
            auto k=read<uint16_t>(in);
            if(!m.transforms.emplace(k,Relation::load(in)).second)
                throw std::runtime_error("duplicate relation");
        }
        if(extended) m.recall=Recall::load(in,m.seen);
        if(multi) m.future=Ahead::load(in,m.seen,m.live,m.parts);
        if(sig[7]>='4') m.hierarchy=Events::load(in,m.live,m.parts,m.seen);
        if(sig[7]>='5') {
            m.transferBytes=read<uint64_t>(in);
            if(!m.transferBytes || m.transferBytes>m.eventBytes())
                throw std::runtime_error("invalid role clock");
            for(unsigned l=0;l<m.links.size();++l)
                m.links[l]=Transfer::load(in,m.transferBytes,l,m.hierarchy.vocabulary(l));
        }
        if(sig[7]>='6') m.language=Language::load(in);
        if(sig[7]=='7') m.distilled=Distilled::load(in);
        if(!in.read(sig,4) || std::string(sig,4)!="done" || in.peek()!=std::char_traits<char>::eof())
            throw std::runtime_error("invalid checkpoint end");
        return m;
    }
    static Model open(const std::string& path) {
        std::ifstream in(path,std::ios::binary);
        if(!in) throw std::runtime_error("cannot open "+path);
        return load(in);
    }
    void store(const std::string& path) const {
        std::string tmp=path+".part";
        std::ofstream out(tmp,std::ios::binary);
        if(!out) throw std::runtime_error("cannot create "+tmp);
        save(out); out.close();
        if(!out || std::rename(tmp.c_str(),path.c_str()))
            throw std::runtime_error("cannot save "+path);
    }
};
} // namespace world
