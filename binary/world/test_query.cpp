#include "query.h"
#include <cassert>
#include <iostream>

using namespace world;
using ctx::Mass;

template<class F> static void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    assert(false);
}

static void conditioned(const Model& m, const State& start) {
    std::vector<int> record{0,-1,255,7};
    auto p = complete(m,start,record,256);
    assert(p.omitted.zero() && !p.omitted_ppm());
    assert(p.paths.size() == 256 && p.marginal(2)[255] == UNIT);
    auto hist = p.marginal(1);
    assert(std::accumulate(hist.begin(),hist.end(),0u) == UNIT);
    Mass total, maxWeight;
    for (int x = 0; x < 256; ++x) {
        State s = start;
        Mass weight = 1;
        Bytes bytes{0,uint8_t(x),255,7};
        for (auto b : bytes) {
            weight = weight * Mass(m.forecast(s)[b]);
            m.advance(s,b);
        }
        auto it = std::find_if(p.paths.begin(),p.paths.end(),
                               [&](const auto& path){ return path.first == bytes; });
        assert(it != p.paths.end() && it->second == weight);
        // Each rounded marginal differs from the exhaustive sum by < one unit.
        auto a = p.retained * Mass(hist[x]), b = weight * Mass(UNIT);
        if (a < b) std::swap(a,b);
        a -= b;
        assert(a < p.retained);
        total.add(weight);
        if (maxWeight < weight) maxWeight = weight;
    }
    assert(total == p.retained);
    for (const auto& path : p.paths)
        if (path.first == p.best) assert(path.second == maxWeight);
    std::mt19937_64 rng(9);
    auto x = p.draw(rng);
    assert(x[0] == 0 && x[2] == 255 && x[3] == 7);
    auto small = complete(m,start,record,1);
    assert(small.retained < p.retained && small.omitted_ppm() > 0);
    Mass upper = small.retained;
    upper.add(small.omitted);
    assert(!(upper < p.retained));
    Mass lost = p.retained;
    lost -= small.retained;
    assert(!(p.retained*Mass(small.omitted_ppm()) < lost*Mass(1000000)));
    assert(complete(m,start,{}).retained == Mass(1));
    rejects([&]{ complete(m,start,{-2}); });
    rejects([&]{ complete(m,start,{256}); });
    rejects([&]{ complete(m,start,{0},0); });
}

static void planning(const Model& m, const State& s) {
    const std::vector<Bytes> menu{{11},{1,2,22}};
    std::array<uint32_t,256> goal{};
    goal[0] = UNIT;
    goal[255] = UNIT/2;
    const auto now = plan(m,s,menu,0,goal);
    auto ask = distinguish(now.options[0],now.options[1]);
    auto later = plan(m,s,menu,1,goal,256);
    auto small = plan(m,s,menu,1,goal,3);
    std::array<Dist,2> d;
    for (size_t i = 0; i < menu.size(); ++i) {
        State prefix = s;
        for (auto b : menu[i]) m.advance(prefix,b);
        d[i] = m.forecast(prefix);
        std::array<uint64_t,256> oracle{};
        for (int x = 0; x < 256; ++x) {
            State t = prefix;
            m.advance(t,uint8_t(x));
            auto r = m.forecast(t);
            for (int y = 0; y < 256; ++y) oracle[y] += uint64_t(d[i][x])*r[y];
        }
        auto& o = later.options[i];
        assert(o.omitted.zero() && !o.omitted_ppm());
        for (int y = 0; y < 256; ++y) assert(o.mass[y] == Mass(oracle[y]));
        assert(o.lower == o.upper && o.den == Mass(uint64_t(UNIT)*UNIT));
        auto expected = Mass(oracle[0])*Mass(UNIT);
        expected.add(Mass(oracle[255]),UNIT/2);
        assert(expected == o.lower);
        auto& partial = small.options[i];
        assert(!(expected < partial.lower) && !(partial.upper < expected));
        assert(partial.omitted_ppm() > 0);
    }
    uint32_t tv = 0;
    Bytes yes;
    for (int y = 0; y < 256; ++y) if (d[0][y] > d[1][y]) {
        tv += d[0][y]-d[1][y];
        yes.push_back(uint8_t(y));
    }
    assert(ask.yes == yes && ask.lo == tv && ask.hi == tv);
    auto fullQ = distinguish(later.options[0],later.options[1]);
    auto shortQ = distinguish(small.options[0],small.options[1]);
    assert(shortQ.lo <= fullQ.lo && fullQ.hi <= shortQ.hi);
    if (small.winner != -1) assert(small.winner == later.winner);
    auto ties = plan(m,s,{{7},{7}},0,goal);
    assert(ties.winner == -1 && ties.tie);
    goal.fill(73);
    assert(plan(m,s,menu,2,goal,1).tie);
    goal[2] = UNIT+1;
    rejects([&]{ plan(m,s,menu,0,goal); });
}

static void information(const Model& m, const State& s) {
    // A small goal keeps this independent exhaustive oracle within uint64_t.
    std::array<uint32_t,256> goal{};
    goal[0] = 60000;
    auto p = probe(m,s,{63},{{11},{22}},goal,1);
    State prefix = s;
    m.advance(prefix,63);
    auto d = m.forecast(prefix);
    assert(d == p.observation);
    uint64_t informed = 0, left = 0, right = 0;
    for (int x = 0; x < 256; ++x) {
        State a = prefix;
        m.advance(a,uint8_t(x));
        State b = a;
        m.advance(a,11);
        m.advance(b,22);
        uint32_t qa = m.forecast(a)[0], qb = m.forecast(b)[0];
        assert(p.choice[x] == size_t(qb > qa));
        uint64_t weight = uint64_t(d[x])*60000;
        informed += weight * std::max(qa,qb);
        left += weight * qa;
        right += weight * qb;
    }
    uint64_t blind = std::max(left,right), scale = uint64_t(UNIT)*UNIT;
    assert(p.fixed == size_t(right > left));
    assert(p.informed == informed/scale && p.blind == blind/scale);
    assert(p.gainNumerator == Mass(informed-blind) && p.den == Mass(scale));
    assert(p.gain == (informed-blind)/scale && p.net == int32_t(p.gain)-1);
    assert(p.worthwhile == (informed-blind > scale));
    goal.fill(UNIT);
    auto zero = probe(m,s,{},{{11},{22}},goal);
    assert(!zero.worthwhile && zero.gainNumerator.zero() && zero.blind == UNIT);
}

int main() {
    Model m;
    for (int i = 0; i < 128; ++i)
        for (auto b : Bytes{11,255,0,22,255,7}) m.learn(b);
    auto before = m.forecast(m.state());
    conditioned(m,m.start());
    planning(m,m.state());
    information(m,m.state());
    std::mt19937_64 a(7), b(7);
    auto sample = generate(m,m.state(),48,a);
    assert(sample.size() == 48 && sample == generate(m,m.state(),48,b));
    assert(m.forecast(m.state()) == before);
    std::cout << "world query checks passed\n";
}
