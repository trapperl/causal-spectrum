// Separate referee. No learner helpers, hashes or sampled context checks.
#include "swap162.h"
#include <algorithm>
#include <functional>
#include <stdexcept>

namespace s162 {
namespace {
void require(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

bool ordered(const Mask &v) {
    return std::adjacent_find(v.begin(), v.end(), std::greater_equal<int>()) == v.end();
}

int project(const Mask &s, const std::array<uint64_t,8> &x) {
    int i = 0;
    for (auto it=s.rbegin(); it!=s.rend(); ++it)
        i = 2*i + ((x[*it/64] >> (*it%64)) & 1);
    return i;
}

// Replay the greedy sequence on each *true* pin, then require an exact
// match of the submitted pins and all nine chronological record IDs.
std::vector<Table> replay(const Tape &t, const Truth &g, const Result &r, Metrics &out) {
    using Change = std::array<uint64_t,8>;
    std::vector<Change> delta(r.n);
    for (int i=0; i<r.n; ++i) {
        const auto &row = t.rows[i];
        int count=0;
        for (int k=0; k<t.d/64; ++k) {
            delta[i][k] = row.pins[0][k] ^ row.pins[1][k];
            count += __builtin_popcountll(delta[i][k]);
        }
        require(count==4 && unsigned(row.mode)<4, "invalid change or mode");
    }
    std::vector<Table> tables(t.m);
    for (int j=0; j<t.m; ++j) {
        const Scope &claim = r.scopes[j];
        const Mask &scope = g.scopes[j];
        require(scope.size()==8 && ordered(scope) && scope.front()>=0 && scope.back()<t.d,
                "invalid truth scope");
        int n[8]{};
        Change used[8]{};
        std::array<int,9> cert[8]{};
        auto &table = tables[j];
        table.fill(255);
        for (int i=0; i<r.n; ++i) {
            const auto &row=t.rows[i];
            for (int k=0; k<2; ++k) {
                int z=256*row.mode+project(scope,row.pins[k]);
                int value=row.lamps[k][j];
                require(value<8 && value==g.tables[j][z], "invalid truth reading");
                require(g.view!=3 || j!=g.missing_lamp || z!=g.missing_index, "invalid censor");
                table[z]=value;
            }
            if (row.lamps[0][j]==row.lamps[1][j]) continue;
            for (int b=0; b<8; ++b) {
                int pin=scope[b], w=pin/64;
                uint64_t bit=uint64_t(1)<<(pin%64);
                if (n[b]==9 || !(delta[i][w] & bit)) continue;
                bool overlap=false;
                for (int k=0; k<t.d/64; ++k) overlap |= (used[b][k]&delta[i][k])!=0;
                if (overlap) continue;
                for (int k=0; k<t.d/64; ++k) used[b][k] |= delta[i][k];
                used[b][w] ^= bit;
                cert[b][n[b]++]=i;
            }
        }
        Mask expected;
        std::vector<std::array<int,9>> proof;
        for (int b=0; b<8; ++b) if (n[b]==9) {
            expected.push_back(scope[b]); proof.push_back(cert[b]);
        }
        require(expected==claim.pins && proof==claim.witnesses, "evidence support certificate");
        out["pins_certified"] += expected.size();
        if (expected.size()!=8) table.fill(255);
        else {
            ++out["scopes"];
            out["scopes_first2"] += j<2;
            out["cells"] += 1024-std::count(table.begin(),table.end(),255);
        }
        require(table==claim.table, "evidence projected table");
    }
    return tables;
}

struct Link {
    const Table *table;
    int here[256], away[256], count;
};

void expand(int *dst, int bits) {
    dst[0]=0;
    for (int n=1; bits; bits &= bits-1, n*=2)
        for (int k=0; k<n; ++k) dst[n+k]=dst[k] | (bits & -bits);
}

// Enumerate all incident indicators, including partial intersections.
// On an edge touching only part of B, the local row is repeated as the
// other bits of B vary. Identical projections need no observations.
Stat count_pairs(const Mask &b, int parent, const Truth &g, const std::vector<Table> &tables,
                 const std::vector<Mask> &incident) {
    Mask lamps{parent};
    for (int pin : b) for (int j : incident[pin])
        if (std::find(lamps.begin(),lamps.end(),j)==lamps.end()) lamps.push_back(j);
    std::vector<Link> links(lamps.size());
    int i=0, size=1<<b.size();
    for (int j : lamps) {
        auto &link = links[i++];
        link.table = &tables[j];
        const Mask &s=g.scopes[j];
        int free=255, n=1;
        link.here[0]=0;
        for (int pin : b) {
            auto it=std::find(s.begin(),s.end(),pin);
            int bit=it==s.end()?0:1<<(it-s.begin());
            free &= ~bit;
            for (int k=0; k<n; ++k) link.here[n+k]=link.here[k] | bit;
            n*=2;
        }
        link.count=1<<__builtin_popcount(free);
        expand(link.away,free);
    }
    Stat total{b,0,0,0};
    for (int a=0; a<size; ++a) for (int c=0; c<a; ++c) {
        bool hole=false;
        bool conflict=false;
        for (const auto &link : links) {
            int u=link.here[a], v=link.here[c];
            if (u==v) continue;
            const auto &table=*link.table;
            for (int k=0; k<link.count && !conflict; ++k)
                for (int z=link.away[k]; z<1024; z+=256) {
                    int x=table[z+u], y=table[z+v];
                    if (x==255 || y==255) hole=true;
                    else if (x!=y) { conflict=true; break; }
                }
            if (conflict) break;
        }
        if (conflict) ++total.diff;
        else if (!hole) ++total.same;
        else ++total.unknown;
    }
    return total;
}

void masks(const Truth &g, const Result &r, const std::vector<Table> &tables,
           const std::vector<Mask> &incident, Metrics &out) {
    if (g.view==2) for (const auto &table : tables) {
        bool seen[4096]{};
        for (int x=0; x<256; ++x) {
            int code=0;
            for (int mode=0; mode<4; ++mode) {
                int value=table[mode*256+x];
                if (value==255) { code=-1; break; }
                code=8*code+value;
            }
            if (code>=0) {
                require(!seen[code], "invalid noninjective C indicator");
                seen[code]=true;
                ++out["injective_rows"];
            }
        }
    }

    // Enumerating local integers in increasing order visits their subsets
    // first. Propagate any unresolved proper submask through immediate parents.
    struct Checked { const Stat *s; bool done=false, part=false, possible=false; };
    std::map<Mask,Checked> index;
    for (const Stat &s : r.stats)
        require(index.emplace(s.mask,Checked{&s}).second, "evidence duplicate count");
    std::map<Mask,bool> parts;
    for (const Part &p : r.parts)
        require(parts.emplace(p.pins,false).second, "evidence duplicate part");
    for (size_t j=0; j<tables.size(); ++j) {
        bool skip[256]{}, blocked[256]{};
        for (int local=1; local<256; ++local) {
            Mask b;
            for (int bit=0; bit<8; ++bit) if ((local>>bit)&1) {
                int child=local^(1<<bit);
                skip[local] |= skip[child];
                blocked[local] |= blocked[child];
                b.push_back(g.scopes[j][bit]);
            }
            if (skip[local]) continue;
            auto it=index.find(b);
            require(it!=index.end(), "evidence missing mask");
            auto &checked=it->second;
            if (!checked.done) {
                Stat got=count_pairs(b,j,g,tables,incident);
                auto &sent=*checked.s;
                require(sent.same==got.same && sent.diff==got.diff && sent.unknown==got.unknown,
                        "evidence mask counts");
                checked.done=true;
                checked.part=got.same && !blocked[local];
                checked.possible=got.same || got.unknown;
                auto found=parts.find(b);
                require(checked.part==(found!=parts.end()), "evidence part minimality");
                if (checked.part) found->second=true;
                ++out["masks"];
                out["mask_pairs"]+=got.same+got.unknown+got.diff;
                out["mask_unknown"]+=got.unknown;
            }
            skip[local]=checked.part;
            blocked[local] |= checked.possible;
        }
    }
    require(size_t(out["masks"])==index.size(), "evidence extra mask");
    for (const auto &item : parts) require(item.second, "evidence extra part");
}

// Direct independent comparison for every emitted part. Scan all contexts
// even after the first difference and count the one-cell exceptions.
void decisions(const Truth &g, const std::vector<Table> &tables, const Mask &lamps,
               const Part &p, const std::string &region, Metrics &out) {
    require(p.cls.size()==16 && p.relation.size()==256, "evidence part dimensions");
    int mates[16]{}, broken=0, sensitive=0;
    size_t pos=0;
    for (int a=0; a<16; ++a) {
        int rep=a;
        for (int b=0; b<a; ++b)
            if (p.relation[16*a+b]==1) { rep=b; break; }
        require(p.cls[a]==rep && p.relation[16*a+a]==1, "evidence canonical class");
        for (int b=a+1; b<16; ++b) {
            int differences=0, alt_diff=0;
            int observed=1;
            Witness first{};
            for (int j : lamps) {
                int u=0, v=0, bits=0;
                const auto &s=g.scopes[j];
                for (int i=0; i<4; ++i) {
                    auto at=std::find(s.begin(),s.end(),p.pins[i]);
                    require(at!=s.end(), "invalid true block incidence");
                    int bit=1<<(at-s.begin());
                    bits |= bit;
                    if ((a>>i)&1) u|=bit;
                    if ((b>>i)&1) v|=bit;
                }
                for (int mode=0; mode<4; ++mode) for (int z=0; z<256; ++z) if (!(bits&z)) {
                    int x=mode*256+z+u, y=mode*256+z+v;
                    const auto &truth=g.tables[j];
                    auto other=[&](int t) -> int {
                        return g.view==3 && j==g.missing_lamp && t==g.missing_index
                               ? g.alternate : truth[t];
                    };
                    differences += truth[x]!=truth[y];
                    alt_diff += other(x)!=other(y);
                    int l=tables[j][x], h=tables[j][y];
                    if (!observed) continue;
                    if (l==255 || h==255) observed=2;
                    else if (l!=h) {
                        observed=0;
                        first={a,b,j,mode,z};
                    }
                }
            }
            if (!differences) { ++mates[a]; ++mates[b]; }
            broken+=differences==1;
            int expected=(differences==0)!=(alt_diff==0)?2:int(!differences);
            int said=p.relation[16*a+b];
            if (expected==2) {
                ++sensitive;
                require(said==2, "unsafe resolution of hidden comparison");
                ++out["d_unknown"];
            }
            if (said==1) require(expected==1, "unsafe certified swap");
            require(said==observed && p.relation[16*b+a]==observed, "evidence spelling pair");
            require((p.cls[a]==p.cls[b])==(said==1), "evidence class partition");
            if (said==0 && a==p.cls[a] && b==p.cls[b]) {
                require(pos<p.why.size(), "evidence missing separator");
                const auto &w=p.why[pos++];
                require(w.a==a && w.b==b && w.lamp==first.lamp && w.mode==first.mode &&
                        w.outside==first.outside, "evidence separating witness");
            }
            ++out[said==0?"diff":said==1?"same":"unknown"];
            if (said==expected) {
                ++out["pairs_correct"];
                ++out[region+"_pairs_correct"];
            }
        }
    }
    require(pos==p.why.size(), "evidence surplus separator");
    out["why"]+=pos;
    int singles=0;
    for (int m : mates) {
        require(m<=1, "invalid truth matching");
        singles+=m==0;
    }
    require(singles==(g.view==1?2:0) && broken==(g.view==1), "invalid truth exception");
    require(sensitive==(g.view==3 && lamps.front()==g.missing_lamp), "invalid hidden pair");
    out["one_cell_splits"]+=broken;
}

} // namespace

Metrics verify(const Tape &t, const Truth &g, const Result &r) {
    Metrics out;
    for (const char *key : {"complete","pins_certified","scopes","scopes_first2","cells",
             "masks","mask_pairs","mask_unknown","parts","same","diff","unknown","pairs_correct",
             "why","d_unknown","unsafe","injective_rows","one_cell_splits","isolated_scopes",
             "cycle_scopes","isolated_parts","cycle_parts","isolated_pairs_correct",
             "cycle_pairs_correct"}) out[key]=0;
    require(t.d==128 || t.d==512, "invalid panel size");
    require(t.m==3*t.d/16 && unsigned(g.view)<4 && int(g.tables.size())==t.m &&
            int(g.scopes.size())==t.m && int(g.blocks.size())==t.d/4, "invalid truth dimensions");
    require(!r.conflict && r.n>0 && r.n<=int(t.rows.size()) && int(r.scopes.size())==t.m,
            "evidence invalid support report");
    if (g.view==3)
        require(unsigned(g.missing_lamp)<unsigned(t.m) && g.missing_index>=768 &&
                g.missing_index<1024 && unsigned(g.alternate)<8 &&
                g.alternate!=g.tables[g.missing_lamp][g.missing_index], "invalid alternate cell");
    auto tables=replay(t,g,r,out);
    std::vector<Mask> incident(t.d);
    for (int j=0; j<t.m; ++j)
        for (int pin : g.scopes[j]) incident[pin].push_back(j);
    std::map<Mask,std::string> regions;
    std::vector<bool> covered(t.d);
    for (size_t i=0; i<g.blocks.size(); ++i) {
        const auto &block=g.blocks[i];
        bool isolated=i<g.blocks.size()/2;
        require(block.size()==4 && ordered(block), "invalid truth block");
        for (int pin : block) {
            require(unsigned(pin)<unsigned(t.d) && !covered[pin], "invalid truth cover");
            covered[pin]=true;
            require(incident[pin].size()==(isolated?1:2) &&
                    incident[pin]==incident[block.front()], "invalid truth wiring");
        }
        regions[block]=isolated?"isolated":"cycle";
    }
    for (int j=0; j<t.m; ++j) if (r.scopes[j].pins.size()==8)
        ++out[incident[g.scopes[j][0]].size()==1?"isolated_scopes":"cycle_scopes"];
    if (out["scopes"]!=t.m) {
        require(r.parts.empty() && r.stats.empty(), "evidence unresolved scope");
        return out;
    }
    for (const auto &p : r.parts) {
        auto it=regions.find(p.pins);
        require(it!=regions.end() && g.view!=2, "evidence false part");
        ++out["parts"];
        ++out[it->second+"_parts"];
        decisions(g,tables,incident[p.pins[0]],p,it->second,out);
    }
    masks(g,r,tables,incident,out);
    int target=g.view==2?0:t.d/4;
    out["complete"]=out["cells"]==1024*t.m-(g.view==3) && out["parts"]==target &&
                    out["pairs_correct"]==120*target && out["d_unknown"]==(g.view==3?2:0) &&
                    (g.view!=2 || (out["injective_rows"]==256*t.m && !out["mask_unknown"]));
    return out;
}
} // namespace s162
