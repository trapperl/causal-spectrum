#pragma once
// 168 §8B. The learner knows only packet layout, opaque actions and observed bytes.
// No task stages, latent variables, expected answers or generator in this binary.
#include "../state.h"
#include <numeric>
#include <set>
#include <tuple>
#include <utility>
#include <random>
#include <stdexcept>

namespace compound {
using world::Dist;
using world::UNIT;
using u64 = uint64_t;
using u128 = __uint128_t;
using Id = uint16_t;
constexpr Id unknown = UINT16_MAX;
constexpr unsigned inputs = 10, slots = 32, block = 256;
using Cue = std::array<uint8_t,inputs>;
using Values = std::array<Id,slots>;
using Key = std::array<Id,8>;
using Counts = std::array<uint16_t,256>;
using Terms = std::vector<uint8_t>;
using UDist = std::array<u64,256>;
using Rows = std::vector<Values>;
using Labels = std::vector<uint8_t>;
inline void require(bool ok) {
    if(!ok) throw std::logic_error("compound invariant failed");
}
enum class Mode { Full, Flat, One, Unmerged, Broken, Expire, Direct, Shuffled,
                  NoText, NoImage, NoSound };
inline unsigned source(unsigned i) { return i<2 ? 0 : i<6 ? 1 : 2; }
inline int missing(Mode m) {
    return m==Mode::NoText ? 0 : m==Mode::NoImage ? 1 : m==Mode::NoSound ? 2 : -1;
}
inline u64 square(int64_t v) { return u64(v*v); }
inline u64 loss(const Dist& q,unsigned y) {
    u64 s=0;
    for(auto v:q) s+=square(v);
    return s+square(UNIT)-2*u64(UNIT)*q.at(y);
}
// Integer apportionment, ties by byte. Only the count smoother reserves
// a unit. Weighted averages of positive integer forecasts already preserve it.
inline Dist grid(const UDist& w, bool reserve=false) {
    const u64 sum=std::accumulate(w.begin(),w.end(),u64(0));
    require(sum>0);
    const unsigned scale=UNIT-(reserve?256:0);
    Dist q{};
    std::array<u64,256> rem{};
    std::array<unsigned,256> ix{};
    unsigned left=UNIT;
    for(unsigned i=0;i<256;++i) {
        u128 a=u128(w[i])*scale;
        q[i]=unsigned(a/sum)+reserve;
        rem[i]=u64(a%sum);
        ix[i]=i;
        left-=q[i];
    }
    require(left<256);
    if(left) {
        std::nth_element(ix.begin(),ix.begin()+left,ix.end(),[&](unsigned i,unsigned j){
            return rem[i]!=rem[j]?rem[i]>rem[j]:i<j;
        });
        for(unsigned j=0;j<left;++j) ++q[ix[j]];
    }
    return q;
}
inline Dist uniform() { Dist q; q.fill(UNIT/256); return q; }
inline Dist smooth(const Counts& n,const Dist& parent) {
    UDist w{};
    for(unsigned j=0;j<256;++j) w[j]=u64(UNIT)*n[j]+8ull*parent[j];
    return grid(w,true);
}
inline Dist prior(const Labels& y) {
    Counts c{};
    for(auto b:y) ++c[b];
    return smooth(c,uniform());
}
inline Key project(const Values& x,const Terms& f) {
    Key k{};
    for(size_t i=0;i<f.size();++i) k.at(i)=x.at(f[i]);
    return k;
}
template<class T> void permute(std::vector<T>& v,std::mt19937& rng) {
    for(size_t i=v.size();i>1;--i) {
        const u64 lim=(u64(1)<<32)/i*i;
        u64 k;
        do k=rng(); while(k>=lim);
        std::swap(v[i-1],v[k%i]);
    }
}
// A primitive histogram times its spelling's multiplicity reconstructs
// every count exactly. IDs are local to the node which published them.
using Primitive = std::vector<std::pair<Id,Id>>;
inline Primitive reduce(const Counts& n, Id& g) {
    g=0;
    for(auto v:n) g=std::gcd(g,v);
    require(g>0);
    Primitive p;
    for(unsigned j=0;j<256;++j) if(n[j]) p.emplace_back(j,n[j]/g);
    return p;
}
struct Spelling { Key key; Id role, multiplicity; };
struct Role { Primitive row; Dist forecast; };
struct Rule {
    Terms fields;
    std::vector<Spelling> spell;
    std::vector<Role> roles;
    uint32_t parents=0, leaves=0;
    unsigned depth=0;
    bool walked=false;
    // When present, the map itself contains all supporting rows. This is
    // the index of the opposite spelling and the response it excludes.
    Id contrast=unknown, excluded=unknown;
    void witness() {
        contrast=excluded=unknown;
        if(fields.size()<2) return;
        std::set<Id> outcomes;
        for(auto& r:roles) for(auto e:r.row) outcomes.insert(e.first);
        for(Id b:outcomes) {
            std::vector<std::set<Key>> reduced(fields.size());
            auto supports=[&](const Spelling& s) {
                for(auto e:roles.at(s.role).row) if(e.first==b) return true;
                return false;
            };
            auto drop=[](Key k,size_t j) { k[j]=unknown; return k; };
            for(auto& s:spell) if(supports(s))
                for(size_t j=0;j<fields.size();++j) reduced[j].insert(drop(s.key,j));
            for(size_t i=0;i<spell.size();++i) if(!supports(spell[i])) {
                bool ok=true;
                for(size_t j=0;j<fields.size();++j)
                    if(!reduced[j].count(drop(spell[i].key,j))) { ok=false; break; }
                if(ok) { contrast=Id(i); excluded=b; return; }
            }
        }
    }
    Id lookup(const Values& x) const {
        if(fields.empty()) return unknown;
        Key k=project(x,fields);
        auto it=std::lower_bound(spell.begin(),spell.end(),k,
            [](const Spelling& s,const Key& a){return s.key<a;});
        return it!=spell.end() && it->key==k ? it->role : unknown;
    }
    u64 bytes() const {
        u64 s=sizeof(Rule)+fields.capacity()*sizeof(uint8_t)
              +spell.capacity()*sizeof(Spelling)+roles.capacity()*sizeof(Role);
        for(auto& r:roles) s+=r.row.capacity()*sizeof(Primitive::value_type);
        return s;
    }
};
inline Rule fit(const Terms& f,const Rows& x,const Labels& y,const Dist& root,bool unmerged) {
    require(!f.empty() && f.size()<=8 && x.size()==y.size() && x.size()<=2*block);
    std::map<Key,Counts> byKey;
    for(size_t i=0;i<x.size();++i) {
        Key k=project(x[i],f);
        if(std::find(k.begin(),k.end(),unknown)==k.end()) ++byKey[k][y[i]];
    }
    Rule out; out.fields=f; out.spell.reserve(byKey.size());
    std::map<Primitive,Id> alphabet;
    std::vector<Counts> totals;
    std::vector<Primitive> defs;
    for(auto& kv:byKey) {
        Id g;
        auto primitive=reduce(kv.second,g);
        Id id=Id(defs.size());
        if(!unmerged) id=alphabet.emplace(primitive,id).first->second;
        if(id==defs.size()) {
            defs.push_back(primitive);
            totals.push_back(Counts{});
        }
        for(auto [b,n]:primitive) totals[id][b]+=g*n;
        out.spell.push_back({kv.first,id,g});
    }
    out.roles.reserve(defs.size());
    for(size_t r=0;r<defs.size();++r)
        out.roles.push_back({std::move(defs[r]),smooth(totals[r],root)});
    return out;
}

// M has one unit edge per observed site from a role to the outside cue
// (all remaining raw slots in this action). Neither test outcomes nor
// response bytes enter the column. Never form W densely.
inline std::vector<Dist> walk(const Rule& r,const Rows& x,bool shuffle,unsigned seed) {
    std::map<std::array<Id,inputs>,Id> columns;
    std::vector<Id> rows,cols;
    for(auto& a:x) {
        Id row=r.lookup(a);
        if(row==unknown) continue;
        std::array<Id,inputs> c{};
        for(unsigned j=0;j<inputs;++j) if(!(r.leaves&(1u<<j))) c[j]=a[j];
        rows.push_back(row);
        cols.push_back(columns.emplace(c,Id(columns.size())).first->second);
    }
    if(shuffle) {
        std::mt19937 rng(seed);
        auto original=cols;
        permute(cols,rng);
        require(std::is_permutation(cols.begin(),cols.end(),original.begin()));
    }
    auto pass=[&](const std::vector<Id>& from,const std::vector<Id>& to,
                  const std::vector<Dist>& v,size_t count) {
        std::vector<UDist> acc(count);
        for(size_t i=0;i<from.size();++i) {
            const auto& q=v.at(from[i]);
            auto& dst=acc.at(to[i]);
            for(size_t j=0;j<256;++j) dst[j]+=q[j];
        }
        std::vector<Dist> z;
        for(auto& w:acc) z.push_back(grid(w));
        return z;
    };
    std::vector<Dist> base;
    for(auto& k:r.roles) base.push_back(k.forecast);
    auto context=pass(rows,cols,base,columns.size());
    auto averaged=pass(cols,rows,context,base.size());
    for(size_t r0=0;r0<base.size();++r0) {
        UDist w{};
        for(size_t j=0;j<256;++j) w[j]=base[r0][j]+averaged[r0][j];
        averaged[r0]=grid(w);
    }
    return averaged;
}

struct Node {
    unsigned address=0;
    Dist root{};
    Rule rule;
};
struct Read {
    Dist q;
    unsigned depth;
    uint32_t path, sources;
    bool walked;
};
struct Memory {
    Values v;
    uint32_t rampLength=0;
    uint8_t last=0;
    Memory() { v.fill(unknown); }
    void advance(unsigned gap,bool expire) {
        require(gap<=4096);
        for(unsigned i=0;i<gap;++i) {
            last=uint8_t(i);
            ++rampLength;
            if(expire && rampLength==256) v.fill(unknown);
        }
    }
};
struct Model {
    Mode mode;
    std::vector<Node> nodes;
    explicit Model(Mode m):mode(m){}
    void annotate(Rule& r) const {
        r.depth=1;
        for(unsigned i:r.fields) {
            if(i<inputs) r.leaves|=1u<<i;
            else {
                auto& p=nodes.at(i-inputs).rule;
                require(!p.fields.empty());
                r.parents|=(1u<<(i-inputs))|p.parents;
                r.leaves|=p.leaves;
                r.depth=std::max(r.depth,p.depth+1);
            }
        }
    }
    // All eligible registers are written BEFORE seeing the probe. No access
    // to earlier answers, other episodes or the evidence buffer.
    Memory observe(const Cue& cue,unsigned cut=0) const {
        Memory m;
        for(unsigned i=0;i<inputs;++i) if(int(source(i))!=missing(mode)) m.v[i]=cue[i];
        for(size_t n=0;n<nodes.size();++n) {
            auto& r=nodes[n].rule;
            if(mode==Mode::Flat || (mode==Mode::One && r.depth>1)) continue;
            if(cut && (cut==3 || cut==r.depth)) continue;
            m.v.at(inputs+n)=r.lookup(m.v);
        }
        return m;
    }
    Read predict(const Memory& m,unsigned address) const {
        for(auto& n:nodes) if(n.address==address) {
            Id k=n.rule.lookup(m.v);
            if(k==unknown) return {n.root,0,0,0,false};
            return {n.rule.roles.at(k).forecast,n.rule.depth,n.rule.parents,
                    n.rule.leaves,n.rule.walked};
        }
        return {uniform(),0,0,0,false};
    }
    u64 bytes() const {
        u64 n=sizeof(*this)+nodes.capacity()*sizeof(Node)+sizeof(Memory);
        for(auto& a:nodes) n+=a.rule.bytes()-sizeof(Rule);
        return n;
    }
};

struct Candidate {
    Rule rule;
    u64 gain, cost;
    std::vector<Dist> mixture;
    std::vector<Id> committed;
    bool jointOnly=false;
};
struct Stats {
    unsigned tried=0, shortlisted=0, walks=0, promoted=0, merges=0;
    std::vector<u64> added;
};
inline bool better(const Candidate& a,const Candidate& b) {
    u128 x=u128(a.gain)*b.cost, y=u128(b.gain)*a.cost;
    if(x!=y) return x>y;
    return std::make_tuple(a.rule.roles.size(),a.cost,a.rule.fields.size(),a.rule.fields) <
           std::make_tuple(b.rule.roles.size(),b.cost,b.rule.fields.size(),b.rule.fields);
}
// Find a spelling missing from one response's support but observed with
// another response. A difference mask per positive row turns shrinking
// into a hitting-set deletion test. Use only discovery evidence.
inline std::set<Terms> contrasts(const Terms& eligible,const Rows& rows,const Labels& y) {
    std::set<Terms> out;
    if(y.empty()) return out;
    require(rows.size()==y.size());
    for(auto b:std::set<uint8_t>(y.begin(),y.end())) {
        for(size_t i=0;i<rows.size();++i) if(y[i]!=b) {
            uint32_t key=0;
            for(auto j:eligible) if(rows[i][j]!=unknown) key|=1u<<j;
            std::vector<uint32_t> diff;
            for(size_t k=0;k<rows.size();++k) if(y[k]==b) {
                uint32_t mask=0;
                for(auto j:eligible) if(rows[k][j]!=unknown && rows[i][j]!=rows[k][j])
                    mask|=1u<<j;
                diff.push_back(mask);
            }
            auto supported=[&](uint32_t use) {
                return std::any_of(diff.begin(),diff.end(),[&](auto d){return !(d&use);});
            };
            if(supported(key)) continue;
            for(auto j:eligible) if(!supported(key&~(1u<<j))) key&=~(1u<<j);
            Terms f;
            for(auto j:eligible) if(key&(1u<<j)) {
                require(supported(key&~(1u<<j)));
                f.push_back(j);
            }
            // Wildcards above make shrinking conservative. Require a
            // complete observed projection for each deletion as well.
            bool complete=true;
            for(auto drop:f) {
                bool found=false;
                for(size_t k=0;k<rows.size() && !found;++k) if(y[k]==b) {
                    found=true;
                    for(auto j:f) if(j!=drop && rows[k][j]!=rows[i][j]) found=false;
                }
                complete &= found;
            }
            if(complete && f.size()>=2) out.insert(f);
        }
    }
    return out;
}
inline std::vector<Terms> menu(const Rows& rows,Mode mode,unsigned seed,const Labels& y={}) {
    // Exhaust all small groups. If the 256 larger proposals would overflow,
    // rotate the sorted menu with a seeded permutation, never by labels.
    Terms eligible;
    for(unsigned i=0;i<slots;++i) {
        std::set<Id> vals;
        for(auto& x:rows) if(x[i]!=unknown) vals.insert(x[i]);
        if(vals.size()>1) eligible.push_back(uint8_t(i));
    }
    std::vector<Terms> front,large;
    Terms use;
    auto visit=[&](auto&& visit,size_t begin)->void {
        for(size_t j=begin;j<eligible.size();++j) {
            use.push_back(eligible[j]);
            if(use.size()<=2) front.push_back(use);
            else large.push_back(use);
            if(use.size()<(mode==Mode::Flat?8:4)) visit(visit,j+1);
            use.pop_back();
        }
    };
    visit(visit,0);
    // Score all singleton marginals before reserving a zero-marginal proposal.
    std::stable_sort(front.begin(),front.end(),
                     [](auto& a,auto& b){return a.size()<b.size();});
    if(large.size()>256) {
        std::mt19937 rng(seed);
        permute(large,rng);
        auto witness=contrasts(eligible,rows,y);
        std::stable_partition(large.begin(),large.end(),
                              [&](const auto& f){return witness.count(f)>0;});
        // Even with extra raw-only rules, the one-promotion rival gets
        // every tuple of three or four published variables.
        std::stable_partition(large.begin(),large.end(),
                              [](const auto& f){return f.front()>=inputs;});
        large.resize(256);
    }
    front.insert(front.end(),large.begin(),large.end());
    return front;
}
inline void breakLinks(Rows& x,unsigned seed) {
    std::mt19937 rng(seed);
    for(size_t j=inputs;j<slots;++j) {
        std::vector<Id> v;
        for(auto& a:x) v.push_back(a[j]);
        permute(v,rng);
        for(size_t i=0;i<x.size();++i) x[i][j]=v[i];
    }
}
inline u64 batchLoss(const Dist& q,const Labels& y) {
    u64 b=0;
    for(auto c:y) b+=loss(q,c);
    return b;
}
struct Training {
    Model& m;
    unsigned addr, seed;
    Stats& stats;
    Rows x;
    Labels y;
    Dist root{};
    std::vector<Candidate> choices;
    Training(Model& m,unsigned addr,unsigned seed,Stats& s):m(m),addr(addr),seed(seed),stats(s) {
        require(m.nodes.size()<slots-inputs);
        for(auto& n:m.nodes) require(n.address!=addr);
    }
    void shortlist(Candidate candidate) {
        // One place always remains available for the best pure interaction.
        if(choices.size()<64) choices.push_back(std::move(candidate));
        else {
            auto first=std::find_if(choices.begin(),choices.end(),
                                    [](const auto& c){return c.jointOnly;});
            auto victim=choices.end()-1;
            if(first==victim && !candidate.jointOnly) --victim;
            if((first!=choices.end() || !candidate.jointOnly) &&
               !better(candidate,*victim)) return;
            *victim=std::move(candidate);
        }
        std::sort(choices.begin(),choices.end(),better);
    }
    // Discovery always precedes the confirmation observations.
    void discover(Rows data,Labels answers) {
        require(data.size()==block && answers.size()==block && x.empty());
        if(m.mode==Mode::Broken) breakLinks(data,seed+11);
        x=std::move(data); y=std::move(answers);
        root=prior(y);
        const auto base=batchLoss(root,y);
        std::set<unsigned> improved;
        for(auto& f:menu(x,m.mode,seed+19,y)) {
            ++stats.tried;
            auto r=fit(f,x,y,root,m.mode==Mode::Unmerged);
            // Reapplying smoothing to the same distribution can improve loss
            // slightly even when the feature makes no distinction at all.
            if(r.roles.empty() || std::all_of(r.roles.begin(),r.roles.end(),
                    [&](const Role& role){return role.row==r.roles.front().row;}))
                continue;
            m.annotate(r);
            u64 score=0;
            for(size_t i=0;i<x.size();++i) {
                Id id=r.lookup(x[i]);
                score+=loss(id==unknown?root:r.roles[id].forecast,y[i]);
            }
            if(score>=base) continue;
            if(f.size()==1) improved.insert(f[0]);
            bool joint=f.size()>1;
            for(auto j:f) if(improved.count(j)) joint=false;
            u64 cost=r.bytes();
            shortlist({std::move(r),base-score,cost,{},{},joint});
        }
        stats.shortlisted+=unsigned(choices.size());
    }
    void commit(Rows& next) {
        require(next.size()==block);
        if(m.mode==Mode::Broken) breakLinks(next,seed+12);
        for(auto& c:choices) {
            if(m.mode!=Mode::Direct) c.mixture=walk(c.rule,x,m.mode==Mode::Shuffled,seed+17);
            for(auto& a:next) c.committed.push_back(c.rule.lookup(a));
        }
    }
    static bool passes(u64 old0,u64 old1,u64 now0,u64 now1) {
        return old0>now0 && old1>now1 && old0+old1-now0-now1>=block*square(UNIT)/1024;
    }
    void publish(const Rows& next,const Labels& answers) {
        require(answers.size()==block && next.size()==block);
        u64 base[2]={};
        for(unsigned i=0;i<block;++i) base[i/(block/2)]+=loss(root,answers[i]);
        Candidate* winner=nullptr;
        for(auto& c:choices) {
            u64 direct[2]={},mixed[2]={};
            for(unsigned i=0;i<block;++i) {
                auto id=c.committed.at(i);
                auto& d=id==unknown?root:c.rule.roles.at(id).forecast;
                auto& w=id==unknown||c.mixture.empty()?d:c.mixture.at(id);
                direct[i/(block/2)]+=loss(d,answers[i]);
                mixed[i/(block/2)]+=loss(w,answers[i]);
            }
            bool use=passes(direct[0],direct[1],mixed[0],mixed[1]);
            auto now=use?mixed:direct;
            if(!passes(base[0],base[1],now[0],now[1])) continue;
            c.rule.walked=use;
            c.gain=base[0]+base[1]-now[0]-now[1];
            if(!winner || better(c,*winner)) winner=&c;
        }
        x.insert(x.end(),next.begin(),next.end());
        y.insert(y.end(),answers.begin(),answers.end());
        Node n; n.address=addr; n.root=prior(y);
        if(winner) {
            auto& r=n.rule;
            r=fit(winner->rule.fields,x,y,n.root,m.mode==Mode::Unmerged);
            m.annotate(r);
            r.witness();
            if(winner->rule.walked) {
                auto v=walk(r,x,m.mode==Mode::Shuffled,seed+17);
                for(size_t j=0;j<v.size();++j) r.roles[j].forecast=v[j];
                r.walked=true; ++stats.walks;
            }
            ++stats.promoted;
            stats.merges+=unsigned(r.spell.size()-r.roles.size());
        }
        // Node slots (including their inline roots) are charged at reserve
        // time. A root in a spare slot can cost zero additional bytes.
        const auto old=m.bytes();
        const auto capacity=m.nodes.capacity();
        const auto tables=n.rule.bytes()-sizeof(Rule);
        require(n.rule.fields.empty() || tables>0);
        m.nodes.push_back(std::move(n));
        const auto added=(m.nodes.capacity()-capacity)*sizeof(Node)+tables;
        require(m.bytes()==old+added);
        stats.added.push_back(added);
    }
};
} // namespace compound
