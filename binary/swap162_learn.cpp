// Only the paired tape and its prefix length enter discovery.
#include "swap162.h"
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace s162 {
namespace {
constexpr uint8_t hole = 255;

struct Evidence {
    std::array<uint64_t,8> used{};
    std::array<int,9> ids{};
    int count = 0;

    void offer(int row, int pin, const std::array<int,4>& changes) {
        if (count == 9) return;
        for (int q : changes)
            if (q != pin && ((used[q/64] >> (q%64)) & 1)) return;
        for (int q : changes)
            if (q != pin) used[q/64] |= uint64_t(1) << (q%64);
        ids[count++] = row;
    }
};

// Record references are kept only when the other changed pins are disjoint.
// The comparison method uses counts in place of evidence, never a mixture.
void support(const Tape& t, Result& r, bool frequency) {
    std::vector<Evidence> proof(frequency ? 0 : t.m*t.d);
    std::vector<int> flips(t.d), hits(frequency ? t.m*t.d : 0);
    for (int i=0; i<r.n; ++i) {
        const Record& f = t.rows[i];
        std::array<int,4> changes;
        int k = 0;
        for (int w=0; 64*w<t.d; ++w) {
            uint64_t bits = f.pins[0][w] ^ f.pins[1][w];
            for (; bits; bits &= bits-1) {
                int pin = 64*w + __builtin_ctzll(bits);
                if (pin >= t.d || k == 4) throw std::runtime_error("invalid change set");
                changes[k++] = pin;
                ++flips[pin];
            }
        }
        if (k != 4 || f.mode < 0 || f.mode >= 4)
            throw std::runtime_error("invalid paired record");
        for (int j=0; j<t.m; ++j) {
            if (f.lamps[0][j] >= 8 || f.lamps[1][j] >= 8)
                throw std::runtime_error("invalid observed symbol");
            if (f.lamps[0][j] == f.lamps[1][j]) continue;
            for (int pin : changes) {
                if (frequency) ++hits[j*t.d+pin];
                else proof[j*t.d+pin].offer(i,pin,changes);
            }
        }
    }
    for (int j=0; j<t.m; ++j) {
        Scope& s = r.scopes[j];
        s.table.fill(hole);
        if (frequency) {
            s.pins.resize(t.d);
            std::iota(s.pins.begin(),s.pins.end(),0);
            std::partial_sort(s.pins.begin(),s.pins.begin()+8,s.pins.end(),[&](int p,int q){
                int64_t x = int64_t(hits[j*t.d+p])*std::max(1,flips[q]);
                int64_t y = int64_t(hits[j*t.d+q])*std::max(1,flips[p]);
                return x == y ? p < q : x > y;
            });
            s.pins.resize(8);
            std::sort(s.pins.begin(),s.pins.end());
        } else {
            for (int p=0; p<t.d; ++p) {
                const Evidence& e = proof[j*t.d+p];
                if (e.count == 9) {
                    s.pins.push_back(p);
                    s.witnesses.push_back(e.ids);
                }
            }
            if (s.pins.size() > 8) r.conflict = true;
        }
    }
}

void project(const Tape& t, Result& r) {
    for (int i=0; i<r.n; ++i) {
        const Record& f = t.rows[i];
        for (int j=0; j<t.m; ++j) {
            Scope& s = r.scopes[j];
            if (s.pins.size() != 8) continue;
            for (int side : {0,1}) {
                int x = f.mode*256;
                for (int b=0; b<8; ++b) {
                    int p = s.pins[b];
                    x |= int((f.pins[side][p/64] >> (p%64)) & 1) << b;
                }
                uint8_t& symbol = s.table[x];
                if (symbol == hole) symbol = f.lamps[side][j];
                else if (symbol != f.lamps[side][j]) r.conflict = true;
            }
        }
    }
}

enum Relation : uint8_t { different, same, unknown };
enum Boundary : uint8_t { clear, unresolved, skip };

// Each byte holds one observed mode. The second word is its validity mask.
// This compares four exact symbols at once, with holes masked on either side.
struct Cell { uint32_t value=0, known=0; };

struct Indicator {
    const Table& table;
    std::vector<int> bit;
    std::array<Cell,256> cells{};
    std::array<Boundary,256> below{};
    int local=0, count=0;
    std::array<int,256> spelling{}, outside{};

    Indicator(const Scope& s, int d) : table(s.table), bit(d) {
        for (int b=0; b<8; ++b) bit[s.pins[b]] = 1<<b;
        for (int x=0; x<256; ++x)
            for (int mode=0; mode<4; ++mode) {
                uint8_t v = table[256*mode+x];
                if (v == hole) continue;
                cells[x].value |= uint32_t(v) << (8*mode);
                cells[x].known |= uint32_t(255) << (8*mode);
            }
    }

    // A mask can straddle a scope. Pins outside this indicator map to zero.
    void index(const Mask& pins) {
        int n = 1;
        for (int p : pins) {
            for (int x=0; x<n; ++x) spelling[n+x] = spelling[x] | bit[p];
            n *= 2;
        }
        count = 0;
        int complement = 255 ^ local;
        for (int y=0; ; y=(y+1+local)&complement) {
            outside[count++] = y;
            if (y == complement) break;
        }
    }

    Relation compare(int a, int b) const {
        int u = spelling[a], v = spelling[b];
        if (u == v) return same;
        uint32_t complete = UINT32_MAX;
        for (int k=0; k<count; ++k) {
            const Cell& x = cells[u | outside[k]];
            const Cell& y = cells[v | outside[k]];
            uint32_t both = x.known & y.known;
            if ((x.value ^ y.value) & both) return different;
            complete &= both;
        }
        return complete == UINT32_MAX ? same : unknown;
    }

    // Record the obstruction at every strict superset in this scope.
    void mark(Boundary status) {
        int complement = 255 ^ local;
        for (int s=complement; s; s=(s-1)&complement)
            below[s|local] = std::max(below[s|local],status);
    }
};

// Produce a concrete first disagreement in (indicator, mode, exterior) order.
// Called only for separated class minima on a certified minimal part.
Witness distinguish(const std::vector<Indicator>& lamps, int a, int b) {
    for (int j=0; j<int(lamps.size()); ++j) {
        const Indicator& l = lamps[j];
        if (!l.local || l.spelling[a] == l.spelling[b]) continue;
        for (int t=0; t<4; ++t)
            for (int k=0; k<l.count; ++k) {
                int y = l.outside[k];
                uint8_t u = l.table[256*t+y+l.spelling[a]];
                uint8_t v = l.table[256*t+y+l.spelling[b]];
                if (u != hole && v != hole && u != v) return {a,b,j,t,y};
            }
    }
    throw std::logic_error("missing separation");
}

std::vector<Mask> candidates(const std::vector<Scope>& scopes) {
    std::vector<Mask> masks;
    masks.reserve(255*scopes.size());
    for (const Scope& s : scopes)
        for (int k=1; k<256; ++k) {
            Mask pins;
            pins.reserve(8);
            for (int i=0; i<8; ++i)
                if (k & (1<<i)) pins.push_back(s.pins[i]);
            masks.push_back(std::move(pins));
        }
    std::sort(masks.begin(),masks.end(),[](const Mask& x,const Mask& y){
        return x.size() == y.size() ? x < y : x.size() < y.size();
    });
    masks.erase(std::unique(masks.begin(),masks.end()),masks.end());
    return masks;
}

void search(Result& r, int d) {
    std::vector<Indicator> lamps;
    lamps.reserve(r.scopes.size());
    for (const Scope& s : r.scopes) lamps.emplace_back(s,d);
    std::vector<int> incident, containing;
    std::vector<uint8_t> pairs(256*256);
    for (const Mask& mask : candidates(r.scopes)) {
        incident.clear();
        containing.clear();
        for (int j=0; j<int(lamps.size()); ++j) {
            Indicator& l = lamps[j];
            l.local = 0;
            for (int p : mask) l.local |= l.bit[p];
            if (!l.local) continue;
            incident.push_back(j);
            if (__builtin_popcount(l.local) == int(mask.size())) containing.push_back(j);
        }
        // Every proper subset also occurs in the first containing scope.
        // Compare this scope first for a cheap early exit on disagreements.
        int first = containing.at(0);
        Boundary status = lamps[first].below[lamps[first].local];
        if (status == skip) continue;
        std::iter_swap(incident.begin(),std::find(incident.begin(),incident.end(),first));
        for (int j : incident) lamps[j].index(mask);

        int n = 1<<mask.size();
        int counts[3]{};
        for (int a=0; a<n; ++a) {
            pairs[a*n+a] = same;
            for (int b=a+1; b<n; ++b) {
                Relation verdict = same;
                for (int j : incident) {
                    Relation v = lamps[j].compare(a,b);
                    if (v == different) { verdict = different; break; }
                    if (v == unknown) verdict = unknown;
                }
                ++counts[verdict];
                pairs[a*n+b] = pairs[b*n+a] = verdict;
            }
        }
        r.stats.push_back({mask,counts[same],counts[different],counts[unknown]});
        if (!counts[same] && !counts[unknown]) continue;
        bool minimal = status == clear && counts[same];
        for (int j : containing) lamps[j].mark(minimal ? skip : unresolved);
        if (!minimal) continue;

        Part part;
        part.pins = mask;
        part.relation.assign(pairs.begin(),pairs.begin()+n*n);
        for (int a=0; a<n; ++a) {
            int rep = 0;
            while (pairs[a*n+rep] != same) ++rep;
            part.cls.push_back(rep);
        }
        for (int a=0; a<n; ++a)
            if (part.cls[a] == a)
                for (int b=a+1; b<n; ++b)
                    if (part.cls[b] == b && pairs[a*n+b] == different)
                        part.why.push_back(distinguish(lamps,a,b));
        r.parts.push_back(std::move(part));
    }
}
} // namespace

Result learn(const Tape& t, int n, bool frequency) {
    if (n < 0 || n > int(t.rows.size()) || t.d < 8 || t.d > 512 || t.m < 1 || t.m > 96)
        throw std::invalid_argument("invalid tape");
    Result r;
    r.n = n;
    r.scopes.resize(t.m);
    support(t,r,frequency);
    project(t,r);
    if (r.conflict) return r;
    // An unlocalized indicator could invalidate any proposed substitution.
    for (const Scope& s : r.scopes) if (s.pins.size() != 8) return r;
    search(r,t.d);
    return r;
}
} // namespace s162
