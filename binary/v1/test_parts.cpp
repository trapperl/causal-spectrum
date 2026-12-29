// Finding parts, on tables small enough to check by hand or by listing everything.
#include <cstdio>
#include "parts.h"
using namespace v1;
static int failed = 0;
static void expect(bool ok, const char* what) { std::printf("%s  %s\n", ok ? "pass" : "FAIL", what); failed += !ok; }
static int kinds(const std::vector<int>& r) { return int(std::set<int>(r.begin(), r.end()).size()); }

int main() {
    // Four bits, and the next byte is their parity. No smaller group helps.
    auto four = [](bool noise) { Alike::Table m(16, {0, 0}); for (int u = 0; u < 16; ++u) for (int i = 0; i < 8; ++i) ++m[u][noise ? i % 2 : __builtin_parity(u)]; return m; };
    auto even = Alike::exact(four(false));
    bool parity = kinds(even) == 2;
    for (int u = 0; u < 16; ++u) parity = parity && (even[u] == even[0]) == !__builtin_parity(u);
    expect(parity, "all four together split into even and odd");
    bool useless = true;
    for (int mask = 0; mask < 15; ++mask) {
        Alike::Table m(16, {0, 0});
        auto f = four(false);
        for (int u = 0; u < 16; ++u) for (int c = 0; c < 2; ++c) m[u & mask][c] += f[u][c];
        useless = useless && kinds(Alike::exact(m)) <= 2 && [&] { for (auto& r : m) if (r[0] != r[1]) return false; return true; }();
    }
    expect(useless, "every smaller group of them says nothing on its own");
    bool bits = true;
    for (int i = 0; i < 4; ++i) bits = bits && kinds(Alike::child(even, 2, 4, i)) == 2;
    expect(bits, "working back from the parent, each bit needs both values");
    auto pair = Alike::child(even, 4, 2, 0);
    expect(kinds(pair) == 2 && pair[0] == pair[3] && pair[1] == pair[2] && pair[0] != pair[1], "and each pair needs two roles: 00 with 11, 01 with 10");
    bool rebuilt = true;  // a parent over the learned pair roles, not over the bits
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) for (int c = 0; c < 4; ++c) for (int d = 0; d < 4; ++d)
        if (pair[a] == pair[c] && Alike::child(even, 4, 2, 1)[b] == Alike::child(even, 4, 2, 1)[d]) rebuilt = rebuilt && even[a*4+b] == even[c*4+d];
    expect(rebuilt, "a second level built only from those pair roles still knows the answer");
    i64 whole = 0, apart = 0;
    { std::vector<i64> all{0, 0}; for (auto& r : four(false)) { apart += 0; for (int c = 0; c < 2; ++c) all[c] += r[c]; } whole = Alike::loss(all); std::vector<i64> e{64, 0}, o{0, 64}; apart = Alike::loss(e) + Alike::loss(o); }
    expect(whole - apart == 128LL << 16, "knowing the role saves exactly one bit an answer");
    expect(kinds(Alike::exact(four(true))) == 1, "when the answer is a coin toss there is nothing to find");

    // 00 and 01 share a role, 10 and 11 differ. A new neighbor can undo the sharing.
    std::vector<int> two{0, 0, 1, 2};
    expect(kinds(Alike::child(two, 2, 2, 1)) == 2 && kinds(Alike::child(two, 2, 2, 0)) == 2, "10 and 11 keep the second bit apart");
    auto up = Alike::exact({{6, 2}, {3, 1}, {1, 3}, {0, 5}});
    expect(up[0] == up[1] && up[1] != up[2] && up[2] != up[3], "00 and 01 with the same shares become one role");
    auto wide = Alike::exact({{6, 2, 0, 9}, {3, 1, 9, 0}, {1, 3, 0, 0}, {0, 5, 0, 0}});
    expect(wide[0] != wide[1], "a new neighbor that tells them apart splits them again");
    expect(Alike::exact({{1, 1}, {0, 0}})[1] == -1, "a spelling never seen is unknown, not alike");
    auto m = Alike::merge({{8, 0}, {4, 0}, {0, 6}, {0, 2}}, 2);
    expect(m[0] == m[1] && m[2] == m[3] && m[0] != m[2], "joining by least loss finds the same two groups");

    // Pictures: bytes in, the same bytes out, and shares that add up.
    std::vector<Tree::Photo> p(300);
    Rng g(4);
    for (int e = 0; e < 300; ++e) {
        p[e].name = e % 3;
        for (int i = 0; i < Tree::D; ++i) p[e].v[i] = uint8_t(std::min(255, (i / 32 / 8 + e % 3) * 60 + g.below(40)));
    }
    p[0].v[0] = 0; p[0].v[1] = 255;
    Tree t = Tree::teach(p, 7);
    bool sums = true;
    for (int l = 1; l <= Tree::LEVELS; ++l) for (int k = 0; k < Tree::places(l); ++k) {
        std::array<i128,Tree::R> s{};
        for (int u = 0; u < Tree::T; ++u) s[t.role[l][u]] += t.q[l][size_t(k) * Tree::T + u];
        for (auto v : s) sums = sums && (!v || (v > (i128(1) << 40) - Tree::T && v < (i128(1) << 40) + Tree::T));
    }
    expect(sums, "the spellings inside every role add up to one");
    std::vector<char> all(Tree::D, 1), some(Tree::D, 0);
    for (int i = 0; i < Tree::D; ++i) some[i] = i % 32 < 16;
    expect(t.draw(1, 5, &p[7].v, &all) == p[7].v, "with every byte visible it returns the original, 0 and 255 included");
    auto h = t.draw(p[7].name, 5, &p[7].v, &some);
    bool kept = true;
    for (int i = 0; i < Tree::D; ++i) kept = kept && (!some[i] || h[i] == p[7].v[i]);
    expect(kept, "visible bytes are never changed");
    auto other = p[7].v;
    for (int i = 0; i < Tree::D; ++i) if (!some[i]) other[i] = uint8_t(g.below(256));
    expect(t.draw(1, 5, &other, &some) == t.draw(1, 5, &p[7].v, &some) && t.recognize(other, some) == t.recognize(p[7].v, some), "hidden bytes cannot influence anything");
    // Seeing all but one byte: the sum over that byte must match listing all 256.
    auto worth = [&](const Tree::Raw& v, const std::vector<char>& k) { auto s = t.inside(v, k); i128 z = 0; for (auto x : t.crown(s, 1)) z += x; return std::log2(double(z)) - Tree::ONE - s.scale / 65536.0; };
    auto one = p[7].v;
    std::vector<char> but(Tree::D, 1);
    but[100] = 0;
    double listed = 0, direct = -t.cost(one, 1) / 65536.0;
    for (int b = 0; b < 256; ++b) { one[100] = uint8_t(b); listed += std::exp2(-t.cost(one, 1) / 65536.0 - direct); }
    expect(std::abs(worth(p[7].v, all) - direct) < 0.1, "summing upward agrees with the cost read directly");
    expect(std::abs(worth(p[7].v, but) - direct - std::log2(listed)) < 0.1, "a hidden byte is summed over exactly its 256 values");
    Memory mem;
    t.store(mem);
    mem.save("test_parts.tmp");
    Tree back = Tree::from(Memory::load("test_parts.tmp"));
    std::remove("test_parts.tmp");
    expect(back.draw(2, 9) == t.draw(2, 9) && back.cost(p[3].v, 0) == t.cost(p[3].v, 0), "saved and loaded, it draws and scores the same");

    Stream s;
    s.learn("abcabcabc");
    std::array<i64,256> q;
    std::string z = "ab";
    s.forecast(reinterpret_cast<const uint8_t*>(z.data()) + 2, 2, q);
    i64 total = 0;
    for (auto v : q) total += v;
    expect(q['c'] > q['a'] && std::abs(total - (i64(1) << 40)) < 4096, "a stream forecast adds up and has learned c after ab");
    std::printf(failed ? "%d failed\n" : "all passed\n", failed);
    return failed > 0;
}
