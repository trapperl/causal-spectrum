// One learned law. Every prediction in V1, from a pendulum's next position to
// the next letter, is read from one of these. Integers only, no gradients.
//
// A law answers one question with one of K symbols. It starts as a single row
// of counts. A test on the visible fields splits a row in two only when the
// split predicts OTHER episodes better after paying for itself. A row leans on
// its parent for eight counts: q = (n + 8 parent) / (N + 8). Dropping the last
// learned condition is the backoff.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace v1 {
using i64 = long long;
using i128 = __int128;
using Sym = uint8_t;
constexpr i64 UNIT = 1 << 24;  // a forecast is K integers that sum to UNIT
constexpr int PRIOR = 8;

// log2(x) in 1/65536 bits, by repeated squaring.
inline i64 lg(uint64_t x) {
    if (!x) throw std::logic_error("log of zero");
    int e = 63 - __builtin_clzll(x);
    uint64_t m = e >= 31 ? x >> (e - 31) : x << (31 - e);
    i64 r = i64(e) << 16;
    for (int b = 15; b >= 0; --b) {
        m = m * m >> 31;
        if (m >> 32) { m >>= 1; r |= i64(1) << b; }
    }
    return r;
}
inline i64 xlg(i64 n) {
    static const std::vector<i64> small = [] {
        std::vector<i64> t(1 << 16);
        for (i64 i = 2; i < 1 << 16; ++i) t[i] = i * lg(i);
        return t;
    }();
    return n < 1 << 16 ? small[n] : n * lg(n);
}
inline i64 bits(i64 q) { return (24 << 16) - lg(q > 0 ? q : 1); }

// 2^(-b/65536) in units of 2^30, the inverse of lg.
inline i64 weight(i64 b) {
    static const std::array<i64,16> root = [] {
        std::array<i64,16> r{};
        i64 x = i64(1) << 29;  // one half, then repeated square roots
        for (int k = 15; k >= 0; --k) {
            uint64_t target = uint64_t(x) << 30, lo = 0, hi = uint64_t(1) << 31;
            while (hi - lo > 1) { uint64_t m = (lo + hi) / 2; (m * m <= target ? lo : hi) = m; }
            r[k] = x = i64(lo);
        }
        return r;
    }();
    if (b >= i64(30) << 16) return 0;
    i64 w = i64(1) << 30;
    for (int k = 0; k < 16; ++k) if (b >> k & 1) w = w * root[k] >> 30;
    return w >> (b >> 16);
}

struct Rng {  // splitmix64, so every run replays exactly
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    int below(int n) { return int((next() >> 32) * uint64_t(n) >> 32); }
};
inline uint64_t mix(uint64_t a, uint64_t b) { return Rng(a * 1000003 ^ b).next(); }

// The one update rule. Largest remainders get the leftover units.
inline void blend(const uint32_t* n, const int32_t* parent, int32_t* out, int K) {
    i64 N = 0;
    for (int v = 0; v < K; ++v) N += n[v];
    i64 den = N + PRIOR, used = 0;
    static thread_local std::vector<std::pair<i64,int>> rest;
    rest.clear();
    for (int v = 0; v < K; ++v) {
        i64 num = i64(n[v]) * UNIT + i64(PRIOR) * parent[v];
        out[v] = int32_t(num / den);
        used += out[v];
        rest.push_back({-(num % den), v});
    }
    int left = int(UNIT - used);
    if (left) {
        std::partial_sort(rest.begin(), rest.begin() + left, rest.end());
        for (int i = 0; i < left; ++i) ++out[rest[i].second];
    }
}

// a<=t, a==t, a-b<=t, a+b<=t. The last two are the joint candidates.
struct Test { int kind = 0, a = 0, b = 0, t = 0; };
inline int reading(const Test& c, const Sym* x) {
    if (c.kind == 2) return (int(x[c.a]) - x[c.b] + 256) >> 1;
    if (c.kind == 3) return (int(x[c.a]) + x[c.b]) >> 1;
    return x[c.a];
}
inline bool passes(const Test& c, const Sym* x) {
    int v = reading(c, x);
    return c.kind == 1 ? v == c.t : v <= c.t;
}

struct Node { Test test; int kid[2] = {-1, -1}; int up = -1; };

// Rows of evidence for one question. ep decides who may propose a split and
// who may judge it: whole episodes never sit on both sides.
struct Sheet {
    int F = 0;
    std::vector<Sym> x, y;
    std::vector<uint32_t> ep;
    void add(const Sym* f, int v, uint32_t e) {
        x.insert(x.end(), f, f + F);
        y.push_back(Sym(v));
        ep.push_back(e);
    }
    size_t size() const { return y.size(); }
};
struct Growth { int least = 24, most = 1 << 14, pairs = 6; i64 price = 0; };

struct Law {
    std::string name;
    int K = 2;
    std::vector<std::string> fields;
    std::vector<Node> nodes;
    std::vector<uint32_t> n;  // nodes x K, evidence
    std::vector<int32_t> q;   // nodes x K, forecast units, derived from n
    i64 tried = 0, kept = 0, seen = 0;

    Law() = default;
    Law(std::string who, int k, std::vector<std::string> f)
        : name(std::move(who)), K(k), fields(std::move(f)) { clear(); }
    void clear() {
        nodes.assign(1, Node{});
        n.assign(K, 0);
        q.assign(K, 0);
        settle(0);
    }
    int F() const { return int(fields.size()); }
    void settle(int i) {
        std::vector<int32_t> flat;
        const int32_t* up;
        if (nodes[i].up < 0) {
            flat.assign(K, int32_t(UNIT / K));
            for (int v = 0; v < UNIT % K; ++v) ++flat[v];
            up = flat.data();
        } else up = &q[size_t(nodes[i].up) * K];
        blend(&n[size_t(i) * K], up, &q[size_t(i) * K], K);
    }
    int leaf(const Sym* x) const {
        int i = 0;
        while (nodes[i].kid[0] >= 0) i = nodes[i].kid[passes(nodes[i].test, x) ? 1 : 0];
        return i;
    }
    const int32_t* ask(const Sym* x) const { return &q[size_t(leaf(x)) * K]; }
    int draw(const Sym* x, Rng& r) const { return pick(ask(x), r); }
    int pick(const int32_t* p, Rng& r) const {
        int u = r.below(int(UNIT)), v = 0;
        while (v + 1 < K && u >= p[v]) u -= p[v++];
        return v;
    }
    i64 support(int i) const {
        i64 s = 0;
        for (int v = 0; v < K; ++v) s += n[size_t(i) * K + v];
        return s;
    }
    // One real observation. The caller must have forecast it already.
    void learn(const Sym* x, int y, int times = 1) {
        int i = 0;
        for (;;) {
            n[size_t(i) * K + y] += times;
            settle(i);
            if (nodes[i].kid[0] < 0) break;
            i = nodes[i].kid[passes(nodes[i].test, x) ? 1 : 0];
        }
        seen += times;
    }

    // Grow from scratch. Three quarters of the episodes propose tests, the
    // rest judge them. A test stays only if the judges' bits drop by more than
    // the price of writing it down. Then every episode fills the counts.
    void grow(const Sheet& s, uint64_t seed, Growth g = {}) {
        if (s.F != F()) throw std::logic_error("field count");
        clear();
        std::vector<int> order(s.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
        if (!g.price) g.price = (lg(uint64_t(F()) * 1024) + (2 << 16));
        struct Job { int node, lo, mid, hi; };  // [lo,mid) propose, [mid,hi) judge
        auto judge = [&](int r) { return mix(seed, s.ep[r]) % 4 == 0; };
        int cut = int(std::partition(order.begin(), order.end(),
                                     [&](int r) { return !judge(r); }) - order.begin());
        std::vector<int32_t> fit(K);  // forecasts from proposers only, per node
        {
            std::vector<uint32_t> c(K);
            for (int i = 0; i < cut; ++i) ++c[s.y[order[i]]];
            std::vector<int32_t> flat(K, int32_t(UNIT / K));
            for (int v = 0; v < UNIT % K; ++v) ++flat[v];
            blend(c.data(), flat.data(), fit.data(), K);
        }
        std::vector<Job> todo{{0, 0, cut, int(order.size())}};
        Rng rng(mix(seed, 77));
        std::vector<uint32_t> h(256 * K), left(K), total(K), jl(K), jr(K);
        std::vector<int32_t> ql(K), qr(K);
        for (size_t at = 0; at < todo.size(); ++at) {
            Job j = todo[at];
            if (j.mid - j.lo < 2 * g.least || int(nodes.size()) + 2 > g.most) continue;
            std::fill(total.begin(), total.end(), 0);
            for (int i = j.lo; i < j.mid; ++i) ++total[s.y[order[i]]];
            i64 whole = xlg(j.mid - j.lo);
            for (int v = 0; v < K; ++v) whole -= xlg(total[v]);
            if (whole <= 0) continue;
            struct Pick { i64 cost; Test test; };
            std::vector<Pick> best;
            auto scan = [&](Test c) {
                std::fill(h.begin(), h.end(), 0);
                int top = 0;
                // Large rows are thinned for proposing only.
                int step = std::max(1, (j.mid - j.lo) / 60000);
                i64 N = 0;
                for (int i = j.lo + (step > 1 ? rng.below(step) : 0); i < j.mid; i += step, ++N) {
                    int r = order[i], v = reading(c, &s.x[size_t(r) * s.F]);
                    top = std::max(top, v);
                    ++h[size_t(v) * K + s.y[r]];
                }
                std::fill(total.begin(), total.end(), 0);
                for (int v = 0; v <= top; ++v)
                    for (int k = 0; k < K; ++k) total[k] += h[size_t(v) * K + k];
                Pick p{INT64_MAX, c};
                auto weigh = [&](const uint32_t* a, i64 na, int t, int kind) {
                    i64 nb = N - na;
                    if (na * step < g.least || nb * step < g.least) return;
                    i64 cost = xlg(na) + xlg(nb);
                    for (int k = 0; k < K; ++k) cost -= xlg(a[k]) + xlg(total[k] - a[k]);
                    if (cost < p.cost) { p.cost = cost; p.test.t = t; p.test.kind = kind; }
                };
                std::fill(left.begin(), left.end(), 0);
                i64 nl = 0;
                for (int v = 0; v <= top; ++v) {
                    i64 nv = 0;
                    const uint32_t* row = &h[size_t(v) * K];
                    for (int k = 0; k < K; ++k) nv += row[k];
                    if (!nv) continue;
                    if (c.kind == 0) weigh(row, nv, v, 1);
                    for (int k = 0; k < K; ++k) left[k] += row[k];
                    nl += nv;
                    if (v < top) weigh(left.data(), nl, v, c.kind);
                }
                ++tried;
                if (p.cost != INT64_MAX) {
                    p.cost *= step;
                    best.push_back(p);
                }
            };
            for (int f = 0; f < F(); ++f) scan({0, f, 0, 0});
            for (int k = 0; k < g.pairs && F() > 1; ++k) {
                int a = rng.below(F()), b = rng.below(F() - 1);
                b += b >= a;
                scan({2 + rng.below(2), a, b, 0});
            }
            size_t few = std::min<size_t>(best.size(), 4);
            std::partial_sort(best.begin(), best.begin() + few, best.end(),
                              [](const Pick& a, const Pick& b) { return a.cost < b.cost; });
            const int32_t* now = &fit[size_t(j.node) * K];
            i64 gain = 0;
            int win = -1;
            std::vector<int32_t> wl, wr;
            for (size_t c = 0; c < few; ++c) {
                std::vector<uint32_t> nl(K), nr(K);
                std::fill(jl.begin(), jl.end(), 0);
                std::fill(jr.begin(), jr.end(), 0);
                for (int i = j.lo; i < j.hi; ++i) {
                    int r = order[i];
                    bool yes = passes(best[c].test, &s.x[size_t(r) * s.F]);
                    auto& into = i < j.mid ? (yes ? nr : nl) : (yes ? jr : jl);
                    ++into[s.y[r]];
                }
                blend(nl.data(), now, ql.data(), K);
                blend(nr.data(), now, qr.data(), K);
                i64 saved = -g.price;
                for (int v = 0; v < K; ++v) {
                    if (jl[v]) saved += i64(jl[v]) * (bits(now[v]) - bits(ql[v]));
                    if (jr[v]) saved += i64(jr[v]) * (bits(now[v]) - bits(qr[v]));
                }
                if (saved > gain) { gain = saved; win = int(c); wl = ql; wr = qr; }
            }
            if (win < 0) continue;
            ++kept;
            Test t = best[win].test;
            auto no = [&](int r) { return !passes(t, &s.x[size_t(r) * s.F]); };
            int m1 = int(std::partition(order.begin() + j.lo, order.begin() + j.mid, no) - order.begin());
            int m2 = int(std::partition(order.begin() + j.mid, order.begin() + j.hi, no) - order.begin());
            // keep each side as one block: [no-propose][no-judge][yes-propose][yes-judge]
            std::rotate(order.begin() + m1, order.begin() + j.mid, order.begin() + m2);
            int a = int(nodes.size());
            nodes[j.node].test = t;
            nodes[j.node].kid[0] = a;
            nodes[j.node].kid[1] = a + 1;
            Node kid;
            kid.up = j.node;
            nodes.push_back(kid);
            nodes.push_back(kid);
            fit.insert(fit.end(), wl.begin(), wl.end());
            fit.insert(fit.end(), wr.begin(), wr.end());
            int e1 = m1 + (m2 - j.mid);
            todo.push_back({a, j.lo, m1, e1});
            todo.push_back({a + 1, e1, e1 + (j.mid - m1), j.hi});
        }
        refill(s);
    }
    // Recount every episode under the finished tests.
    void refill(const Sheet& s) {
        n.assign(nodes.size() * K, 0);
        q.assign(nodes.size() * K, 0);
        seen = 0;
        for (size_t r = 0; r < s.size(); ++r) count(&s.x[r * s.F], s.y[r]);
        settle();
    }
    // Bulk counting. Forecasts stay stale until settle().
    void count(const Sym* x, int y) {
        ++seen;
        for (int i = 0;; i = nodes[i].kid[passes(nodes[i].test, x) ? 1 : 0]) {
            ++n[size_t(i) * K + y];
            if (nodes[i].kid[0] < 0) break;
        }
    }
    void settle() { for (size_t i = 0; i < nodes.size(); ++i) settle(int(i)); }
    // Mean code length in 1/65536 bits.
    i64 cost(const Sheet& s) const {
        i64 sum = 0;
        for (size_t r = 0; r < s.size(); ++r) sum += bits(ask(&s.x[r * s.F])[s.y[r]]);
        return s.size() ? sum / i64(s.size()) : 0;
    }
};

// Checkpoint primitives. Tests and counts are saved, forecasts are rebuilt.
struct Out {
    std::ostream& f;
    template<class T> void raw(const T& v) { f.write(reinterpret_cast<const char*>(&v), sizeof v); }
    void str(const std::string& s) { raw(int(s.size())); f.write(s.data(), s.size()); }
    template<class T> void vec(const std::vector<T>& v) {
        raw(i64(v.size()));
        f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
    }
};
struct In {
    std::istream& f;
    void need() { if (!f) throw std::runtime_error("checkpoint cut short"); }
    template<class T> void raw(T& v) { f.read(reinterpret_cast<char*>(&v), sizeof v); need(); }
    void str(std::string& s) {
        int n; raw(n);
        if (n < 0 || n > 1 << 20) throw std::runtime_error("checkpoint text");
        s.resize(n); f.read(&s[0], n); need();
    }
    template<class T> void vec(std::vector<T>& v) {
        i64 n; raw(n);
        if (n < 0 || n > i64(1) << 32) throw std::runtime_error("checkpoint size");
        v.resize(n);
        f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T)); need();
    }
};
inline void save(Out& o, const Law& l) {
    o.str(l.name); o.raw(l.K); o.raw(int(l.fields.size()));
    for (auto& s : l.fields) o.str(s);
    o.vec(l.nodes); o.vec(l.n); o.raw(l.tried); o.raw(l.kept); o.raw(l.seen);
}
inline void load(In& i, Law& l) {
    int f;
    i.str(l.name); i.raw(l.K); i.raw(f);
    if (l.K < 2 || l.K > 256 || f < 0 || f > 4096) throw std::runtime_error("checkpoint law");
    l.fields.resize(f);
    for (auto& s : l.fields) i.str(s);
    i.vec(l.nodes); i.vec(l.n); i.raw(l.tried); i.raw(l.kept); i.raw(l.seen);
    if (l.nodes.empty() || l.n.size() != l.nodes.size() * l.K) throw std::runtime_error("checkpoint law");
    for (size_t k = 0; k < l.nodes.size(); ++k) {
        auto& d = l.nodes[k];
        bool leaf = d.kid[0] < 0;
        if (k ? d.up < 0 || d.up >= int(k) : d.up != -1) throw std::runtime_error("checkpoint tree");
        if (!leaf && (d.kid[0] <= int(k) || d.kid[1] <= int(k) || d.kid[0] >= int(l.nodes.size()) ||
                      d.kid[1] >= int(l.nodes.size()) || d.test.a >= f || d.test.b >= f))
            throw std::runtime_error("checkpoint tree");
    }
    l.q.assign(l.n.size(), 0);
    for (size_t k = 0; k < l.nodes.size(); ++k) l.settle(int(k));
}
}  // namespace v1
