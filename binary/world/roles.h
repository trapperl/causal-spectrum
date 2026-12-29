#pragma once
#include "io.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace world {

// One row per completed part, one column per *joint* two-byte continuation.
// Input to add is delayed until both future bytes are real observations.
// Inference sees only the last published snapshot.
class Roles {
public:
    struct Question {
        uint32_t pivot = 0;
        std::vector<uint16_t> outcomes; // (next << 8) | following
        uint64_t above = 0, aboveHits = 0, below = 0, belowHits = 0;
    };

private:
    static constexpr uint32_t unit = 1u << 24;
    static constexpr uint64_t maxRows = uint64_t(1) << 18;
    static constexpr uint64_t maxCells = uint64_t(1) << 26;
    static constexpr uint64_t limit = uint64_t(1) << 40;
    using Wide = __uint128_t;
    using Sparse = std::vector<std::pair<uint8_t,uint32_t>>;
    using Masses = std::array<uint64_t,256>;
    struct Cell { uint64_t n = 0, last = 0; };
    struct Row {
        std::map<uint16_t,Cell> counts;
        uint64_t n = 0, committed = 0;
        uint32_t exact = 0, coarse = 0;
        Sparse walk;
    };
    std::map<uint32_t,Row> rows;
    using Group = std::vector<uint32_t>;
    using Partition = std::map<Group,uint32_t>;
    Partition precise, rough;
    std::vector<Question> cuts;
    uint64_t observations = 0, published = 0, cells = 0, revision = 0;
    uint32_t lastId = 0;
    size_t publishedRows = 0;

    // Never silently reuse a row key for a different set of parts. Counts
    // may change while a class stays intact. A split gets new keys.
    void assign(const Group& group, const Partition& old, Partition& next,
                uint32_t Row::*field) {
        auto it = old.find(group);
        if (it == old.end() && lastId == std::numeric_limits<uint32_t>::max())
            throw std::overflow_error("role IDs exhausted");
        uint32_t key = it == old.end() ? ++lastId : it->second;
        next.emplace(group,key);
        for (auto id : group) rows.at(id).*field = key;
    }

    // Input sums to n*unit. Largest remainders, ties by increasing byte.
    static Sparse apportion(const Masses& a, uint64_t n) {
        std::array<uint32_t,256> out{};
        std::array<std::pair<uint64_t,int>,256> order;
        int used = 0;
        uint32_t left = unit;
        for (int b = 0; b < 256; ++b) if (a[b]) {
            left -= out[b] = uint32_t(a[b]/n);
            order[used++] = {n - a[b]%n,b};
        }
        if (left) {
            std::partial_sort(order.begin(),order.begin()+left,order.begin()+used);
            for (uint32_t k = 0; k < left; ++k) ++out[order[k].second];
        }
        Sparse q;
        q.reserve(used);
        for (int b = 0; b < 256; ++b) if (out[b]) q.emplace_back(b,out[b]);
        return q;
    }

    // D_row^-1 M D_col^-1 M^T applied to each row's next-byte distribution.
    // No matrix of part pairs. All accumulated mass fits below 2^40 * 2^24.
    void share() {
        using Link = std::pair<size_t,uint64_t>;
        std::vector<std::vector<Link>> columns(65536);
        std::vector<Sparse> direct;
        direct.reserve(rows.size());
        for (auto& entry : rows) {
            auto& r = entry.second;
            Masses marginal{};
            for (auto [c,f] : r.counts) {
                uint64_t n = f.n;
                columns[c].emplace_back(direct.size(),n);
                marginal[c >> 8] += n*unit;
            }
            direct.push_back(apportion(marginal,r.n));
        }
        std::vector<Masses> answer(rows.size());
        for (auto& col : columns) {
            if (col.empty()) continue;
            if (col.size() == 1) {
                auto [i,n] = col[0];
                for (auto [b,p] : direct[i]) answer[i][b] += n*p;
                continue;
            }
            Masses donor{};
            uint64_t total = 0;
            for (auto [i,n] : col) {
                total += n;
                for (auto [b,p] : direct[i]) donor[b] += n*p;
            }
            auto q = apportion(donor,total);
            for (auto [i,n] : col)
                for (auto [b,p] : q) answer[i][b] += n*p;
        }
        size_t i = 0;
        for (auto& entry : rows) {
            auto& r = entry.second;
            r.walk = apportion(answer[i++],r.n);
        }
    }

    // Binary squared-error reduction in units of 2^-24. For h hits out
    // of n the fitted residual sum of squares is h - h^2/n.
    static Wide credit(uint64_t h, uint64_t n) { return Wide(h)*h*unit/n; }

    // Discover a question from a row's positive discrepancy with its group.
    // A group can disagree on the joint law even when both marginals agree.
    void split(const Group& group, int depth, Partition& next,
               std::vector<uint64_t>& pool, std::vector<uint8_t>& selected) {
        auto finish = [&] { assign(group,rough,next,&Row::coarse); };
        if (depth == 5 || group.size() <= 1) return finish();
        uint64_t total = 0;
        std::fill(pool.begin(),pool.end(),0);
        for (auto id : group) {
            auto& r = rows.at(id);
            total += r.n;
            for (auto [c,f] : r.counts) pool[c] += f.n;
        }
        if (total < 8) return finish();

        // Rank by total variation scaled by n/(n+4). The common group
        // denominator cancels. The ordering never certifies an exact swap.
        std::vector<std::pair<uint64_t,uint32_t>> rank;
        for (auto id : group) {
            auto& r = rows.at(id);
            Wide gap = 0;
            for (auto [c,f] : r.counts) {
                uint64_t n = f.n;
                Wide a = Wide(n)*total, b = Wide(pool[c])*r.n;
                if (a > b) gap += a-b;
            }
            if (gap) rank.emplace_back(~uint64_t((gap << 16)/(r.n+4)),id);
        }
        std::sort(rank.begin(),rank.end());
        std::set<uint32_t> tried;
        Wide best = unit; // one unit of squared loss to open a split
        Group hi,lo;
        Question saved;
        for (auto choice : rank) {
            if (tried.size() == 4) break;
            auto& seed = rows.at(choice.second);
            if (!tried.insert(seed.exact).second) continue;
            Question q;
            q.pivot = choice.second;
            uint64_t hits = 0;
            for (auto [c,f] : seed.counts) if (Wide(f.n)*total > Wide(pool[c])*seed.n) {
                selected[c] = 1;
                hits += pool[c];
                q.outcomes.push_back(c);
            }
            Group above,below;
            for (auto id : group) {
                auto& r = rows.at(id);
                uint64_t h = 0;
                for (auto [c,f] : r.counts) if (selected[c]) h += f.n;
                if (Wide(h)*total > Wide(hits)*r.n) {
                    above.push_back(id);
                    q.above += r.n;
                    q.aboveHits += h;
                } else {
                    below.push_back(id);
                    q.below += r.n;
                    q.belowHits += h;
                }
            }
            for (auto c : q.outcomes) selected[c] = 0;
            if (q.above < 4 || q.below < 4) continue;
            Wide children = credit(q.aboveHits,q.above) + credit(q.belowHits,q.below);
            Wide parent = credit(hits,total);
            if (children > parent+best) {
                best = children-parent;
                saved = std::move(q);
                hi = std::move(above);
                lo = std::move(below);
            }
        }
        if (hi.empty()) return finish();
        cuts.push_back(std::move(saved));
        split(hi,depth+1,next,pool,selected);
        split(lo,depth+1,next,pool,selected);
    }

public:
    void add(uint32_t part, uint8_t b, uint8_t c) {
        if (!part) throw std::invalid_argument("zero part ID");
        if (observations == limit-1) throw std::overflow_error("joint role count limit");
        uint16_t key = uint16_t((unsigned(b)<<8)|c);
        if (rows.size() == maxRows && !rows.count(part))
            throw std::length_error("role part limit");
        if (cells == maxCells && (!rows.count(part) || !rows.at(part).counts.count(key)))
            throw std::length_error("joint role cell limit");
        auto& r = rows[part];
        auto& n = r.counts[key].n;
        if (!n) ++cells;
        ++n;
        ++r.n;
        ++observations;
    }

    void rebuild() {
        if (published == observations) return;
        Partition exactNext, coarseNext;
        Group all;
        {
            // GCD reduction compares normalized rows without rounding.
            using Signature = std::vector<std::pair<uint16_t,uint64_t>>;
            std::map<Signature,Group> classes;
            for (auto& [id,r] : rows) {
                all.push_back(id);
                uint64_t g = 0;
                for (auto& e : r.counts) g = std::gcd(g,e.second.n);
                Signature key;
                key.reserve(r.counts.size());
                for (auto [c,f] : r.counts) key.emplace_back(c,f.n/g);
                classes[std::move(key)].push_back(id);
            }
            for (auto& entry : classes)
                assign(entry.second,precise,exactNext,&Row::exact);
        }
        cuts.clear();
        std::vector<uint64_t> pool(65536);
        std::vector<uint8_t> selected(65536);
        split(all,0,coarseNext,pool,selected);
        share();
        for (auto& entry : rows) {
            entry.second.committed = entry.second.n;
            for (auto& cell : entry.second.counts) cell.second.last = cell.second.n;
        }
        if (precise != exactNext || rough != coarseNext) ++revision;
        precise.swap(exactNext);
        rough.swap(coarseNext);
        publishedRows = rows.size();
        published = observations;
    }

    // Preserve both clocks. Reconstruct derived questions and walk rows
    // from the last published counts. Pending observations stay invisible.
    void save(std::ostream& out) const {
        write(out,lastId);
        write(out,revision);
        count(out,publishedRows);
        uint64_t deltas = 0;
        for (const auto& [id,r] : rows) {
            size_t used = 0;
            for (auto [c,f] : r.counts) {
                used += f.last != 0;
                deltas += f.n != f.last;
            }
            if (!used) continue;
            write(out,id);
            write(out,r.exact);
            write(out,r.coarse);
            count(out,used);
            for (auto [c,f] : r.counts) if (f.last) {
                write(out,c);
                write(out,f.last);
            }
        }
        write(out,deltas);
        for (const auto& [id,r] : rows) if (r.committed < r.n)
            for (auto [c,f] : r.counts) if (f.last < f.n) {
                write(out,id);
                write(out,c);
                write(out,f.n-f.last);
            }
    }
    static Roles load(std::istream& in) {
        auto require = [](bool ok) {
            if (!ok) throw std::runtime_error("invalid role checkpoint");
        };
        Roles r;
        r.lastId = read<uint32_t>(in);
        r.revision = read<uint64_t>(in);
        size_t n = sizeOf(in,maxRows);
        require((n != 0) == (r.revision != 0) && r.revision <= r.lastId);
        require(n || !r.lastId);
        std::map<uint32_t,Group> exactKeys, coarseKeys;
        uint32_t previous = 0;
        for (size_t i = 0; i < n; ++i) {
            auto id = read<uint32_t>(in);
            auto x = read<uint32_t>(in);
            auto q = read<uint32_t>(in);
            require(id > previous && x && q && x <= r.lastId && q <= r.lastId);
            previous = id;
            exactKeys[x].push_back(id);
            coarseKeys[q].push_back(id);
            size_t k = sizeOf(in,65536);
            require(k && r.cells+k <= maxCells);
            auto& row = r.rows[id];
            for (size_t j = 0; j < k; ++j) {
                auto c = read<uint16_t>(in);
                auto h = read<uint64_t>(in);
                require(h && h < limit-r.observations);
                require(row.counts.emplace(c,Cell{h,h}).second);
                row.n += h;
                r.observations += h;
            }
            r.cells += k;
        }
        for (auto& e : exactKeys) {
            require(!coarseKeys.count(e.first));
            r.precise.emplace(std::move(e.second),e.first);
        }
        for (auto& e : coarseKeys) r.rough.emplace(std::move(e.second),e.first);
        auto rev = r.revision;
        r.rebuild();
        require(rev == r.revision && rev <= r.observations);
        size_t k = sizeOf(in,maxCells);
        for (size_t j = 0; j < k; ++j) {
            auto id = read<uint32_t>(in);
            auto c = read<uint16_t>(in);
            auto h = read<uint64_t>(in);
            require(id && h && h < limit-r.observations);
            auto& row = r.rows[id];
            auto& f = row.counts[c];
            require(f.n == f.last);
            if (!f.n) ++r.cells;
            require(r.rows.size() <= maxRows && r.cells <= maxCells);
            f.n += h;
            row.n += h;
            r.observations += h;
        }
        return r;
    }

    uint32_t exact(uint32_t part) const {
        auto it = rows.find(part);
        return it == rows.end() ? 0 : it->second.exact;
    }
    uint32_t coarse(uint32_t part) const {
        auto it = rows.find(part);
        return it == rows.end() ? 0 : it->second.coarse;
    }
    uint64_t support(uint32_t part) const {
        auto it = rows.find(part);
        return it == rows.end() ? 0 : it->second.committed;
    }
    std::array<uint32_t,256> walk(uint32_t part) const {
        std::array<uint32_t,256> q{};
        auto it = rows.find(part);
        if (it != rows.end()) for (auto [b,p] : it->second.walk) q[b] = p;
        return q;
    }
    size_t parts() const { return publishedRows; }
    size_t exactCount() const { return precise.size(); }
    size_t coarseCount() const { return rough.size(); }
    uint64_t version() const { return revision; }
    uint64_t pairs() const { return cells; }
    const std::vector<Question>& questions() const { return cuts; }
};

} // namespace world
