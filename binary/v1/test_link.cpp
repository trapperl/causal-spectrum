// The link between two kinds of experience, on examples worked by hand.
#include <cstdio>
#include "nav.h"
using namespace v1;
static int failed = 0;
static void expect(bool ok, const char* what) { std::printf("%s  %s\n", ok ? "pass" : "FAIL", what); failed += !ok; }

int main() {
    // Every local forecast is (3,2,3)/8. Situations 0 and 1 have eight answers
    // each, (1,2,5) and (5,2,1). Situation 2 has none. Situation 3 has no source.
    Memory m;
    Law l("view", 3, {"nothing"});
    const int32_t E = UNIT / 8;
    l.q = {3 * E, 2 * E, 3 * E};
    m.add(l);
    using Row = std::array<int32_t,3>;
    const Row base{3*E, 2*E, 3*E};
    auto build = [&](std::vector<i64> counts, int columns) {
        Link k;
        k.profile("photos", columns, counts, {8, 8, 8, 0});
        k.target(m["view"], 2);
        int told[2][3] = {{1, 2, 5}, {5, 2, 1}};
        for (int x = 0; x < 2; ++x) for (int y = 0; y < 3; ++y) for (int i = 0; i < told[x][y]; ++i) k.learn(0, x, base.data(), y);
        k.strength = 16;
        k.compile();
        return k;
    };
    auto ask = [&](const Link& k, int s, int x, unsigned can = 7) { Row r, b; Link::allow(base.data(), 3, can, b.data()); k.apply(b.data(), s, x, can, r.data()); return r; };
    auto k = build({9, 0, 0, 9, 9, 0, 0, 0}, 2);
    expect(ask(k, 0, 2) == Row{2*E, 2*E, 4*E}, "a situation never seen borrows (-1,0,1)/8");
    auto off = k;
    off.on = false;
    expect(ask(off, 0, 2) == base, "switched off, the local forecast returns exactly");
    off.on = true;
    expect(ask(off, 0, 2) == ask(k, 0, 2), "and back on, the linked one");
    expect(build({0, 9, 9, 0, 0, 9, 0, 0}, 2).fix == k.fix, "renaming the source answers changes nothing");
    expect(ask(build({9, 0, 0, 9, 0, 9, 0, 0}, 2), 0, 2) == Row{4*E, 2*E, 2*E}, "taking the other profile reverses the correction");
    expect(ask(build({5, 4, 5, 4, 5, 4, 0, 0}, 2), 0, 2) == base, "identical profiles correct nothing");
    expect(ask(k, 0, 3) == base, "no source evidence, no correction");
    expect(ask(k, 1, 2) == base, "no target evidence for this turn, no correction");
    auto r = ask(k, 0, 2, 6);
    expect(r[0] == 0 && r[1] + r[2] == UNIT && r[2] > 2 * E * 8 / 5 * 1, "an impossible answer stays impossible");
    Law probe = l;
    uint64_t seed = 0;
    for (;; ++seed) {  // a fixed draw that lands a quarter of the way along
        Rng g(seed);
        int32_t even[4] = {UNIT/4, UNIT/4, UNIT/4, UNIT/4};
        Law four("four", 4, {});
        Rng h = g;
        if (four.pick(even, h) != 1) continue;
        Rng a = g, b = g;
        if (probe.pick(base.data(), a) == 0 && probe.pick(ask(k, 0, 2).data(), b) == 1) break;
        if (seed > 100000) break;
    }
    expect(seed <= 100000, "the live row changes what is sampled at the same draw");
    // Saving rebuilds forecasts from counts, so this law needs real evidence.
    Memory saved;
    Law real("view", 3, {"nothing"});
    Sym none[4] = {};
    for (int i = 0; i < 40; ++i) real.learn(none, i % 5 ? 2 : 0);
    saved.add(real);
    k.version = Link::stamp(real);
    auto live = [&](const Link& q, const Law& w) { Row o; q.apply(w.ask(none), 0, 2, 7, o.data()); return o; };
    saved.links.push_back(k);
    saved.save("test_link.tmp");
    auto back = Memory::load("test_link.tmp");
    std::remove("test_link.tmp");
    auto& bl = back.links[0];
    expect(!bl.stale && live(bl, back["view"]) == live(k, real) && back["view"].q == real.q && back["view"].n == real.n,
           "saving and loading keeps the link, and the local evidence untouched");
    bl.on = false;
    Row plain;
    std::copy(real.ask(none), real.ask(none) + 3, plain.begin());
    expect(live(bl, back["view"]) == plain, "withdrawn after loading, the local forecast is exact");
    bl.on = true;
    back["view"].learn(none, 1);
    bl.check(back["view"]);
    std::copy(back["view"].ask(none), back["view"].ask(none) + 3, plain.begin());
    expect(bl.stale && live(bl, back["view"]) == plain, "when the local law changes, its old errors are not used");

    // The same numbers from plain fractions, on random tables.
    Rng g(9);
    double worst = 0;
    bool gains = true;
    for (int trial = 0; trial < 200; ++trial) {
        int X = 5, C = 4;
        std::vector<i64> c(X * C);
        for (auto& v : c) v = g.below(20);
        for (int x = 0; x < X; ++x) c[x * C] += 1;
        Link q;
        q.profile("p", C, c, std::vector<int32_t>(X, 8));
        q.target(m["view"], 1);
        std::vector<std::pair<int,int>> seen;
        for (int i = 0; i < 60; ++i) { int x = g.below(X), y = g.below(3); q.learn(0, x, base.data(), y); seen.push_back({x, y}); }
        q.tau = trial % 2 ? 8 : 0;
        q.compile();
        double f[5][4], p[3] = {.375, .25, .375}, inner = 0, size = 0;
        for (int x = 0; x < X; ++x) { double t = 0; for (int j = 0; j < C; ++j) t += c[x*C+j]; for (int j = 0; j < C; ++j) f[x][j] = c[x*C+j] / t; }
        double d[5][3] = {};
        for (int j = 0; j < C; ++j) {
            double D = 0, h[3] = {};
            for (auto& o : seen) D += f[o.first][j];
            for (auto& o : seen) for (int y = 0; y < 3; ++y) h[y] += (f[o.first][j] - D / 60) * ((o.second == y) - p[y]);
            if (D > 0) for (int x = 0; x < X; ++x) for (int y = 0; y < 3; ++y) d[x][y] += (f[x][j] - D / 60) * h[y] / (D + q.tau);
        }
        for (int x = 0; x < X; ++x) for (int y = 0; y < 3; ++y) worst = std::max(worst, std::abs(d[x][y] - double(q.fix[x*3+y]) / UNIT));
        for (auto& o : seen) for (int y = 0; y < 3; ++y) { inner += ((o.second == y) - p[y]) * d[o.first][y]; size += d[o.first][y] * d[o.first][y]; }
        gains = gains && 2 * inner - size > -1e-9;
    }
    expect(worst < 2e-4, "whole numbers agree with an independent fraction calculation");
    expect(gains, "on its own evidence a link always looks good, even on noise, so that is never the test");

    // Navigation questions never look at the next sample.
    Nav::Start s;
    for (int t = 0; t < 3; ++t) {
        Nav::Shot q;
        q.at = t * 16; q.whole = t < 2;
        for (auto& v : q.v) v = Sym(g.below(128));
        for (auto& v : q.plan) v = Sym(g.below(9));
        s.shots.push_back(q);
    }
    auto other = s;
    for (auto& v : other.shots[2].v) v = Sym(g.below(128));
    bool same = true;
    for (int c = 0; c < 12; ++c) {
        auto a = Nav::ask(s, 1, c), b = Nav::ask(other, 1, c);
        same = same && std::equal(a.x, a.x + Nav::F, b.x) && a.pattern == b.pattern && a.can == b.can;
    }
    expect(same && Nav::fields().size() == Nav::F, "a navigation forecast never sees the next sample");
    std::printf(failed ? "%d failed\n" : "all passed\n", failed);
    return failed > 0;
}
