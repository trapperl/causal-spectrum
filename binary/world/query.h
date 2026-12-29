#pragma once
#include "world.h"
#include "../context/mass.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace world {
namespace query_detail {
using ctx::Mass;
using Histogram = std::array<Mass,256>;

inline Mass times(const Mass& x, uint32_t k) {
    Mass y;
    y.add(x,k);
    return y;
}

// All ratios below are in [0,cap]. Do the rounding after the path sum.
inline uint32_t divide(const Mass& num, const Mass& den, uint32_t cap, bool up = false) {
    if (den.zero()) throw std::domain_error("zero evidence");
    uint32_t lo = 0, hi = cap;
    while (lo < hi) {
        uint32_t mid = lo + (hi-lo+1)/2;
        if (num < times(den,mid)) hi = mid-1;
        else lo = mid;
    }
    return lo + (up && times(den,lo) < num);
}

inline Dist normalize(const Histogram& h, const Mass& total) {
    Dist q{};
    Histogram rem;
    std::array<int,256> order;
    std::iota(order.begin(),order.end(),0);
    uint32_t left = UNIT;
    for (int b : order) if (!h[b].zero()) {
        rem[b] = times(h[b],UNIT);
        q[b] = divide(rem[b],total,UNIT);
        rem[b] -= times(total,q[b]);
        left -= q[b];
    }
    std::stable_sort(order.begin(),order.end(),[&](int x, int y){ return rem[y] < rem[x]; });
    for (uint32_t i = 0; i < left; ++i) ++q[order.at(i)];
    return q;
}

struct Path { State state; Bytes bytes; Mass weight; };
struct Cursor {
    size_t path;
    int rank;
    Mass weight;
    bool operator<(const Cursor& other) const {
        if (weight == other.weight) return path > other.path;
        return weight < other.weight;
    }
};

// On every step the common denominator multiplies by UNIT. An omitted
// prefix can have at most its entire probability left after any evidence.
struct Beam {
    const Model& model;
    size_t limit;
    std::vector<Path> paths;
    Mass omitted = 0, den = 1;

    Beam(const Model& m, const State& start, size_t keep) : model(m), limit(keep) {
        if (!limit) throw std::invalid_argument("beam must be positive");
        paths.push_back({start,{},1});
    }

    void step(int obs) {
        if (obs < -1 || obs > 255) throw std::invalid_argument("invalid observed byte");
        den = times(den,UNIT);
        omitted = times(omitted,UNIT);
        if (obs >= 0) {
            for (auto& p : paths) {
                p.weight = times(p.weight,model.forecast(p.state)[obs]);
                p.bytes.push_back(uint8_t(obs));
                model.advance(p.state,uint8_t(obs));
            }
            return;
        }

        // Each row is sorted by probability. Merge the sorted rows lazily
        // so that the 256 alternatives never require 256 copies of State.
        std::vector<Dist> probs(paths.size());
        std::vector<std::array<int,256>> order(paths.size());
        std::priority_queue<Cursor> heap;
        int k = int(std::min<size_t>(limit,256));
        for (size_t i = 0; i < paths.size(); ++i) {
            const Path& p = paths[i];
            omitted.add(p.weight,UNIT);
            auto& d = probs[i];
            d = model.forecast(p.state);
            auto& a = order[i];
            std::iota(a.begin(),a.end(),0);
            std::partial_sort(a.begin(),a.begin()+k,a.end(),[&](int x, int y) {
                return d[x] == d[y] ? x < y : d[x] > d[y];
            });
            heap.push({i,0,times(p.weight,d[a[0]])});
        }
        std::vector<Path> next;
        while (next.size() < limit && !heap.empty()) {
            auto c = heap.top();
            heap.pop();
            size_t i = c.path;
            const Path& p = paths[i];
            auto b = uint8_t(order[i][c.rank]);
            omitted -= c.weight;
            next.push_back({p.state,p.bytes,std::move(c.weight)});
            next.back().bytes.push_back(b);
            model.advance(next.back().state,b);
            if (++c.rank < k)
                heap.push({i,c.rank,times(p.weight,probs[i][order[i][c.rank]])});
        }
        paths.swap(next);
    }
};
} // namespace query_detail

// A string of marginal modes can combine mutually incompatible futures.
// Rank complete proposals with the ordinary chain rule, exactly. Keep
// greedy on ties. The winning string is only best among these proposals.
struct BlockChoice {
    Bytes bytes;
    ctx::Mass numerator;
    const char* source="greedy";
};
inline BlockChoice rankBlock(const Model& m,const State& prefix,
                             const Ahead::Laws& direct,const Ahead::Laws& greedy) {
    auto mode=[](const Dist& p) {
        return uint8_t(std::max_element(p.begin(),p.end())-p.begin());
    };
    BlockChoice best{{},1,"greedy"};
    Bytes modes;
    for(unsigned j=0;j<Ahead::width;++j) {
        auto b=mode(greedy[j]);
        best.bytes.push_back(b);
        best.numerator=query_detail::times(best.numerator,greedy[j][b]);
        modes.push_back(mode(direct[j]));
    }
    auto tryPath=[&](const Bytes& bytes,const char* source) {
        if(bytes.empty() || bytes==best.bytes) return;
        State s=prefix;
        ctx::Mass n=1;
        bool onGreedy=true;
        for(unsigned j=0;j<Ahead::width;++j) {
            auto b=bytes[j];
            auto v=onGreedy?greedy[j][b]:m.forecast(s)[b];
            n=query_detail::times(n,v);
            onGreedy=onGreedy && mode(greedy[j])==b;
            m.advance(s,b);
        }
        if(best.numerator<n) best={bytes,n,source};
    };
    tryPath(modes,"modes");
    tryPath(m.witness(prefix),"observed");
    return best;
}
inline BlockChoice block(const Model& m,const State& prefix) {
    auto direct=m.ahead(prefix);
    State s=prefix;
    Ahead::Laws greedy;
    for(unsigned j=0;j<Ahead::width;++j) {
        auto& p=greedy[j];
        p=j?m.forecast(s):direct[0];
        m.advance(s,uint8_t(std::max_element(p.begin(),p.end())-p.begin()));
    }
    return rankBlock(m,prefix,direct,greedy);
}

inline Bytes generate(const Model& m, State s, size_t count, std::mt19937_64& rng,bool roles=false) {
    static_assert(UNIT && !(UNIT & (UNIT-1)), "expected power of two");
    Bytes result;
    result.reserve(count);
    for (size_t t = 0; t < count; ++t) {
        const auto q = roles?m.predict(s):m.forecast(s);
        uint32_t z = uint32_t(rng() & (UNIT-1));
        size_t b = 0;
        while (z >= q.at(b)) { z -= q[b]; ++b; }
        result.push_back(uint8_t(b));
        m.advance(s,uint8_t(b));
    }
    return result;
}

struct Posterior {
    Bytes best;
    ctx::Mass retained, omitted, den;
    std::vector<std::pair<Bytes,ctx::Mass>> paths;

    // R is retained compatible mass, U bounds omitted compatible mass.
    // The conditional fraction missing is at most U / (R+U).
    uint32_t omitted_ppm() const {
        auto upper = retained;
        upper.add(omitted);
        return query_detail::divide(query_detail::times(omitted,1000000),upper,1000000,true);
    }
    Bytes draw(std::mt19937_64& rng) const {
        auto z = ctx::Mass::below(retained,rng);
        for (const auto& p : paths) {
            if (z < p.second) return p.first;
            z -= p.second;
        }
        throw std::logic_error("invalid posterior");
    }
    Dist marginal(size_t position) const {
        query_detail::Histogram h;
        for (const auto& p : paths) h[p.first.at(position)].add(p.second);
        return query_detail::normalize(h,retained);
    }
};

// Read only the supplied observations. The MAP, draw and marginals all
// refer to the retained posterior. Zero omitted mass certifies exact sums.
inline Posterior complete(const Model& m, const State& s, const std::vector<int>& mask,
                          size_t beam = 32) {
    query_detail::Beam b(m,s,beam);
    for (int v : mask) b.step(v);
    Posterior p;
    p.omitted = std::move(b.omitted);
    p.den = std::move(b.den);
    ctx::Mass maxWeight;
    for (auto& path : b.paths) {
        if (maxWeight < path.weight) {
            maxWeight = path.weight;
            p.best = path.bytes;
        }
        p.retained.add(path.weight);
        p.paths.emplace_back(std::move(path.bytes),std::move(path.weight));
    }
    if (p.retained.zero()) throw std::domain_error("no retained evidence");
    return p;
}

struct Outcome {
    query_detail::Histogram mass;  // unnormalized retained outcomes
    ctx::Mass omitted, den, lower, upper;
    uint32_t lo = 0, hi = 0;      // utility in units of UNIT, rounded outwards
    uint32_t omitted_ppm() const {
        return query_detail::divide(query_detail::times(omitted,1000000),den,1000000,true);
    }
};

struct Plan {
    std::vector<Outcome> options;
    size_t forecasts=0, reused=0;
    int winner = -1; // no guaranteed unique winner
    bool tie = false;
};

// The action bytes are given. Their likelihood never contributes to utility.
// Delay counts unknown intervening observations. Average the goal over them.
// These bounds cover search truncation only, not unobserved causal effects.
inline Plan plan(const Model& m, const State& s, const std::vector<Bytes>& actions,
                 size_t delay, const std::array<uint32_t,256>& utility, size_t beam = 32) {
    using namespace query_detail;
    auto mm = std::minmax_element(utility.begin(),utility.end());
    if (*mm.second > UNIT || actions.empty()) throw std::invalid_argument("invalid utility or menu");
    Plan p;
    // Cache the terminal law only. Each option and retained path still
    // contributes its full multiplicity, identity and probability.
    auto ids=m.retained();
    std::map<std::vector<uint32_t>,Dist> cached;
    for (const auto& a : actions) {
        Beam b(m,s,beam);
        for (auto x : a) m.advance(b.paths.front().state,x);
        for (size_t t = 0; t < delay; ++t) b.step(-1);
        Outcome out;
        out.den = times(b.den,UNIT);
        out.omitted = times(b.omitted,UNIT);
        for (const auto& path : b.paths) {
            auto [it,fresh]=cached.try_emplace(m.residual(path.state,ids));
            if(fresh) { it->second=m.forecast(path.state); ++p.forecasts; }
            else ++p.reused;
            const auto& q=it->second;
            for (int i = 0; i < 256; ++i) out.mass[i].add(path.weight,q[i]);
        }
        for (int i = 0; i < 256; ++i) out.lower.add(out.mass[i],utility[i]);
        out.upper = out.lower;
        out.lower.add(out.omitted,*mm.first);
        out.upper.add(out.omitted,*mm.second);
        out.lo = divide(out.lower,out.den,UNIT);
        out.hi = divide(out.upper,out.den,UNIT,true);
        p.options.push_back(std::move(out));
    }
    // Every action used the same number of uncertain steps, hence the
    // same denominator. Compare unrounded bounds including exact ties.
    const auto& opts = p.options;
    size_t best = 0;
    for (size_t i = 1; i < opts.size(); ++i)
        if (opts[best].lower < opts[i].lower) best = i;
    bool unique = true, exact = opts[best].lower == opts[best].upper;
    for (size_t i = 0; i < opts.size(); ++i) if (i != best) {
        if (opts[best].lower < opts[i].upper) return p;
        if (opts[best].lower == opts[i].upper) {
            unique = false;
            if (!(opts[i].lower == opts[i].upper)) exact = false;
        }
    }
    if (unique) p.winner = int(best);
    else p.tie = exact;
    return p;
}

struct Question {
    Bytes yes;
    uint32_t lo = 0, hi = 0;  // total variation bounds in units of UNIT
};

// Ask "is the outcome in yes?" The sum of positive differences maximizes
// this event gap. Unexplored mass can lower the gap by at most b's missing
// mass or raise the maximum attainable gap by at most a's missing mass.
inline Question distinguish(const Outcome& a, const Outcome& b) {
    using namespace query_detail;
    Question q;
    Mass gap, den = a.den*b.den;
    for (int i = 0; i < 256; ++i) {
        auto x = a.mass[i]*b.den, y = b.mass[i]*a.den;
        if (y < x) {
            x -= y;
            gap.add(x);
            q.yes.push_back(uint8_t(i));
        }
    }
    auto loss = b.omitted*a.den;
    if (loss < gap) {
        auto lo = gap;
        lo -= loss;
        q.lo = divide(times(lo,UNIT),den,UNIT);
    }
    gap.add(a.omitted*b.den);
    q.hi = divide(times(gap,UNIT),den,UNIT,true);
    return q;
}

struct Probe {
    Dist observation;
    std::array<size_t,256> choice{};  // best action given each answer
    size_t fixed = 0;                 // best single action if answer is ignored
    ctx::Mass gainNumerator, den;     // gainNumerator / den in utility units
    uint32_t blind = 0, informed = 0, gain = 0;
    int32_t net = 0;
    bool worthwhile = false;
};

// Price the information in the response to the SAME request, so the probe's
// physical effects and elapsed time affect both options. In both branches
// the world emits a byte. Only the informed policy can condition on it.
// All actions must be legal for all answers. Ties use the first action.
inline Probe probe(const Model& m, const State& s, const Bytes& request,
                   const std::vector<Bytes>& actions,
                   const std::array<uint32_t,256>& utility, uint32_t cost = 0) {
    using namespace query_detail;
    if (actions.empty() || *std::max_element(utility.begin(),utility.end()) > UNIT || cost > UNIT)
        throw std::invalid_argument("invalid menu, utility or information cost");
    Probe r;
    State asked = s;
    for (auto b : request) m.advance(asked,b);
    r.observation = m.forecast(asked);
    std::vector<Mass> fixed(actions.size());
    Mass informed;
    for (int x = 0; x < 256; ++x) {
        State answered = asked;
        m.advance(answered,uint8_t(x));
        uint64_t best = 0;
        for (size_t i = 0; i < actions.size(); ++i) {
            State branch = answered;
            for (auto b : actions[i]) m.advance(branch,b);
            auto q = m.forecast(branch);
            uint64_t value = 0; // at most UNIT squared
            for (int y = 0; y < 256; ++y) value += uint64_t(q[y])*utility[y];
            fixed[i].add(Mass(value),r.observation[x]);
            if (value > best) { best = value; r.choice[x] = i; }
        }
        informed.add(Mass(best),r.observation[x]);
    }
    auto it = std::max_element(fixed.begin(),fixed.end());
    r.fixed = size_t(it-fixed.begin());
    r.den = Mass(uint64_t(UNIT)*UNIT);
    r.gainNumerator = informed;
    r.gainNumerator -= *it;
    r.worthwhile = times(r.den,cost) < r.gainNumerator;
    r.blind = divide(*it,r.den,UNIT);
    r.informed = divide(informed,r.den,UNIT);
    r.gain = divide(r.gainNumerator,r.den,UNIT);
    r.net = int32_t(r.gain)-int32_t(cost);
    return r;
}
} // namespace world
