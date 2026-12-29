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
    {
        // Hand-made laws: a sum of the last two dials, a threshold and an equality
        // further back, and a difference 24 dials back. Every kind of warning.
        Memory m; Pict f;
        f.teach(m, noise(3), 7, 40, 4);
        auto plant = [&](int k, Test t) {
            auto& l = m[Pict::law(k)];
            l = laws(k + 1, k, t)[Pict::law(k)];
        };
        plant(5, {3, 5, 6, 25});
        plant(9, {0, 7, 0, 30});
        plant(12, {1, 9, 0, 24});
        plant(30, {2, 5 + 23, 6, 127});
        plant(39, {0, 5, 0, 20});
        Eye slow(m, f, Quick::Original), lit(m, f, Quick::Literal), fast(m, f), prep(m, f, Quick::Prepared);
        int kind = f.leaves[0], hit = 0, miss = 0;
        const int32_t* e = &f.recall[size_t(kind) * f.dials];
        auto wrong = [&](const Eye& a, const Eye& b, int rounds) {
            Rng w(5);
            int bad = 0;
            for (int i = 0; i < rounds; ++i) {
                std::vector<int32_t> v(f.dials);
                for (int k = 0; k < f.dials; ++k) v[k] = e[k] + (i % 2 ? w.below(Pict::K) - Pict::MID : w.below(9) - 4) * f.unit(k);
                std::vector<std::array<int,2>> x, y;
                bad += a.cost(v, kind, &x) != b.cost(v, kind, &y);
                for (int k = 0; k < f.dials; ++k) { bad += x[k][0] != y[k][0]; (y[k][1] ? miss : hit) += 1; }
            }
            return bad;
        };
        expect(!wrong(slow, fast, 4000) && hit && miss, "the shortcut lands on the same rows, with hits and misses");
        expect(!wrong(slow, lit, 4000) && !wrong(slow, prep, 4000), "so do the plainer shortcuts");
        bool four = true;
        int at[4][2] = {{24, 24}, {26, 24}, {24, 26}, {26, 26}};
        for (auto& q : at) {
            std::vector<int32_t> v(e, e + f.dials);
            v[3] = e[3] + (q[0] - Pict::MID) * f.unit(3);
            v[4] = e[4] + (q[1] - Pict::MID) * f.unit(4);
            std::vector<std::array<int,2>> x, y;
            slow.cost(v, kind, &x);
            fast.cost(v, kind, &y);
            four = four && x[5][0] == y[5][0] && x[5][0] == (q[0] == 26 && q[1] == 26 ? 1 : 2);
        }
        expect(four, "two harmless changes that matter together are caught");
        auto far = [&](int k, int c, int d) { return fast.quick.swaps[size_t(k) * Pict::K + c] >> (d - 1) & 1; };
        expect(far(6, 40, 24) && !far(5, 40, 24) && !(fast.quick.swaps[size_t(5) * Pict::K + 40] >> 24), "a warning reaches 24 dials and no further");
        expect(!far(6, 27, 3) && far(6, 31, 3), "a setting on the same side of a threshold raises no warning");
        auto cut = fast;
        for (auto& q : cut.quick.swaps) q &= ~(1u << 23);
        expect(wrong(slow, cut, 4000) > 0, "removing one needed warning is noticed");
        std::vector<char> some(Pict::D), every(Pict::D, 1);
        for (int c = 0; c < Pict::D; ++c) some[c] = c % 3 == 0;
        auto page = noise(3);
        std::vector<std::string> bad(24);
        parallel(24, [&](int i) {
            bad[i] = differ(slow, fast, page[i], i % 2 ? some : every);
            if (bad[i].empty()) bad[i] = differ(slow, fast, i % 3, i);
        });
        expect(std::all_of(bad.begin(), bad.end(), [](auto& q) { return q.empty(); }), "readings, finished pictures and drawings are identical");
        m.save("test_pict.tmp");
        auto back = Memory::load("test_pict.tmp");
        std::remove("test_pict.tmp");
        Pict g = Pict::from(back);
        Eye again(back, g);
        expect(differ(slow, again, page[1], some).empty(), "and after saving and loading");
    }
    std::printf(failed ? "%d failed\n" : "all passed\n", failed);
    return failed > 0;
}
