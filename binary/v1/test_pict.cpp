// Small repeatable checks for pictures, on invented data. Exits 1 on failure.
#include <cstdio>
#include "pict.h"
using namespace v1;

static int failed = 0;
static void expect(bool ok, const char* what) { std::printf("%s  %s\n", ok ? "pass" : "FAIL", what); failed += !ok; }
template<class F> static bool refuses(F f) { try { f(); } catch (const std::runtime_error&) { return true; } return false; }

static std::vector<Pict::Page> noise(int names, bool same = false) {
    std::vector<Pict::Page> p(300);
    Rng g(3);
    for (int i = 0; i < 300; ++i) {
        p[i].name = i % names;
        for (int c = 0; c < Pict::D; ++c) p[i].v[c] = same ? 50 : c % 7 ? int16_t(g.below(128)) : 0;
        if (!same && i < 32) p[i].v[0] = Pict::FULL;  // bright values together in a dark column
    }
    return p;
}
// Laws that ask nothing, except that dial `at` splits on one test.
static Memory laws(int dials, int at, Test test) {
    Memory m;
    for (int k = 0; k < dials; ++k) {
        Law l(Pict::law(k), Pict::K, Pict::fields());
        if (k == at) {
            l.nodes.resize(3);
            l.nodes[0].test = test;
            for (int s = 0; s < 2; ++s) { l.nodes[0].kid[s] = s + 1; l.nodes[s + 1].up = 0; }
            l.n.assign(3 * Pict::K, 0);
            l.q.assign(3 * Pict::K, 0);
            l.n[Pict::K] = l.n[2 * Pict::K + 1] = 40;
            l.n[0] = l.n[1] = 40;
            l.settle();
        }
        m.add(std::move(l));
    }
    return m;
}

int main() {
    {
        Memory m; Pict f;
        f.teach(m, noise(3), 7, 8, 8);
        Eye e(m, f);
        auto r = e.read(f.turn(noise(3)[0]));
        expect(r.cost > 0 && f.b[0].n + f.b[1].n + f.b[2].n == 600, "near-black columns train and read");
        auto bad = m;
        bad.tables["picture tree"][5 * f.leaves[0] + 3] = 0;
        expect(refuses([&] { Pict::from(bad); }), "a saved tree with an empty kind is refused");
        expect(Pict::from(m).leaves == f.leaves, "a sound saved tree loads");
    }
    {
        Memory m; Pict f;
        f.teach(m, noise(3, true), 7, 8, 8);
        expect(f.leaves.size() == 3, "identical pictures stay in one kind per name");
    }
    {
        Memory m; Pict f;
        auto odd = noise(3);
        odd[5].name = 3;
        expect(refuses([&] { f.teach(m, noise(2), 7, 8, 8); }), "a missing training name is refused");
        expect(refuses([&] { f.teach(m, odd, 7, 8, 8); }), "an unknown training name is refused");
        expect(refuses([&] { f.teach(m, {}, 7, 8, 8); }), "an empty training bank is refused");
    }
    {
        Pict f;
        f.dials = 30;
        int slot = 5 + Pict::BACK - 1, all = Pict::K;
        auto count = [&](const std::vector<int>& g) { return *std::max_element(g.begin(), g.end()) + 1; };
        auto left = laws(30, 24, {2, slot, 7, 127}), right = laws(30, 24, {2, 7, slot, 127}), sum = laws(30, 24, {3, 7, slot, 20});
        expect(count(f.swaps(left, 0)) == all, "a paired test 24 dials later separates settings, first operand");
        expect(count(f.swaps(right, 0)) == all, "and as second operand");
        expect(count(f.swaps(sum, 0)) > 1, "and in a sum");
        // Here only x <= other + 1 is asked, which 0 and 1 always both pass.
        auto g = f.swaps(laws(30, 24, {2, slot, 7, 128}), 0);
        expect(count(g) == all - 1 && g[0] == g[1], "and only the two settings no question can separate are joined");
        Sym x[Pict::F + 4] = {}, y[Pict::F + 4] = {};
        x[slot] = 10; y[slot] = 30; x[7] = y[7] = 20;
        const int32_t *a = left["dial 24"].ask(x), *b = left["dial 24"].ask(y);
        expect(!std::equal(a, a + Pict::K, b), "with a reachable forecast that differs");
        expect(count(f.swaps(laws(30, 25, {0, slot, 0, 20}), 0)) == 1, "25 dials later the setting is out of reach");
    }
    {
        Pict f;
        f.dials = 1;
        f.mean.assign(Pict::D, 64 * Pict::FINE);
        f.worth.assign(Pict::D, 256);
        f.pattern.assign(Pict::D, 0);
        f.pattern[0] = 1 << Pict::ONE;
        f.spread = {300};
        auto g = f.swaps(laws(1, -1, {}), 0);
        expect(f.code(0, 0, 0) == f.code(0, 32, 0) && f.show({0}).v[0] == 64 && f.show({32}).v[0] == 66, "one code, two different drawings");
        expect(g[24] == g[30] && f.show({0}).v[0] != f.show({600}).v[0], "one forecast, two different drawings");
    }
    std::printf(failed ? "%d failed\n" : "all passed\n", failed);
    return failed > 0;
}
