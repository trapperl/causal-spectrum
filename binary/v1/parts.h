// Parts found from raw bytes. Nothing here is told what an edge, a face or a
// letter is.
//
// A part is a group of spellings the model may treat alike because what goes on
// around them is alike. That is the swap rule used as a proposal: put two
// spellings in one role when exchanging them does not change the forecast of
// the outside. Every spelling can still be recovered, because the role is
// always followed by which member it was.
#pragma once
#include <unordered_map>
#include "pend.h"

namespace v1 {
// ---- proposing roles from a table of spelling x outside answer --------------
struct Alike {
    using Table = std::vector<std::vector<i64>>;
    static i64 loss(const std::vector<i64>& n) {  // L(G) in 1/65536 bits
        i64 t = 0, s = 0;
        for (auto v : n) { t += v; s += v ? xlg(v) : 0; }
        return (t ? xlg(t) : 0) - s;
    }
    // Rows that agree exactly, by cross products. Unseen rows get no role.
    static std::vector<int> exact(const Table& m) {
        std::vector<int> role(m.size(), -1), first;
        std::vector<i64> n;
        for (auto& r : m) { i64 t = 0; for (auto v : r) t += v; n.push_back(t); }
        for (size_t u = 0; u < m.size(); ++u) {
            if (!n[u]) continue;
            for (size_t k = 0; k < first.size() && role[u] < 0; ++k) {
                size_t v = first[k];
                bool same = true;
                for (size_t c = 0; c < m[u].size() && same; ++c) same = i128(m[u][c]) * n[v] == i128(m[v][c]) * n[u];
                if (same) role[u] = int(k);
            }
            if (role[u] < 0) { role[u] = int(first.size()); first.push_back(int(u)); }
        }
        return role;
    }
    // Join the two groups whose merger costs the outside forecast least, until
    // only the wanted number is left.
    static std::vector<int> merge(Table m, int want) {
        std::vector<int> role(m.size()), alive;
        std::vector<i64> own;
        for (size_t u = 0; u < m.size(); ++u) { role[u] = int(u); alive.push_back(int(u)); own.push_back(loss(m[u])); }
        auto cost = [&](int a, int b) {
            std::vector<i64> s(m[a]);
            for (size_t c = 0; c < s.size(); ++c) s[c] += m[b][c];
            return loss(s) - own[a] - own[b];
        };
        std::vector<std::vector<i64>> d(m.size(), std::vector<i64>(m.size()));
        parallel(int(m.size()), [&](int a) { for (int b = 0; b < a; ++b) d[a][b] = cost(a, b); });
        while (int(alive.size()) > want) {
            int x = alive[1], y = alive[0];
            for (int a : alive) for (int b : alive) if (b < a && d[a][b] < d[x][y]) { x = a; y = b; }
            for (size_t c = 0; c < m[y].size(); ++c) m[y][c] += m[x][c];
            own[y] = loss(m[y]);
            for (auto& r : role) if (r == x) r = y;
            alive.erase(std::find(alive.begin(), alive.end(), x));
            for (int a : alive) if (a != y) d[std::max(a, y)][std::min(a, y)] = cost(a, y);
        }
        for (auto& r : role) r = int(std::find(alive.begin(), alive.end(), r) - alive.begin());
        return role;
    }
    // Which values of one child the parent can tell apart. parent[] is indexed
    // by a tuple in base `values`; two values share a role only when the parent
    // agrees for every setting of the other children. A tuple never seen (-1)
    // counts as its own answer, so nothing is joined on missing evidence.
    static std::vector<int> child(const std::vector<int>& parent, int values, int children, int which) {
        size_t step = 1;
        for (int i = children - 1; i > which; --i) step *= values;
        std::map<std::vector<int>,int> seen;
        std::vector<int> out;
        for (int a = 0; a < values; ++a) {
            std::vector<int> s;
            for (size_t u = 0; u < parent.size(); ++u) if (u / step % values == 0) s.push_back(parent[u + a * step]);
            out.push_back(seen.insert({s, int(seen.size())}).first->second);
        }
        return out;
    }
    static std::vector<int> shuffled(std::vector<int> role, uint64_t seed) {
        Rng g(seed);
        for (size_t i = role.size(); i > 1; --i) std::swap(role[i-1], role[g.below(int(i))]);
        return role;
    }
};

// ---- a picture as a tree of parts -------------------------------------------
// 1,024 original bytes. Each byte has one of 16 roles. Four neighbors make a
// tuple, the tuple has one of 16 roles, and so on up to four quarters. The same
// dictionary serves every place at its level. One law draws, finishes and names.
struct Tree {
    static constexpr int SIDE = 32, D = 1024, R = 16, T = R * R * R * R, LEVELS = 4, NAMES = 3;
    static constexpr int ONE = 40, MSG = 20;  // expansion and message scales
    using Raw = std::array<uint8_t, D>;
    struct Photo { int name; Raw v; };
    static int across(int level) { return SIDE >> level; }
    static int places(int level) { return level > 2 ? across(level) * across(level) : 1; }

    int depth = LEVELS;                         // 1: disconnected two by two groups
    std::array<int32_t,256> leaf{};             // byte to role
    std::array<i64,256> bytes{};                // counts
    std::array<std::vector<int32_t>,LEVELS+1> role;   // tuple to role
    std::array<std::vector<int32_t>,LEVELS+1> count;  // place x tuple
    std::vector<int32_t> top;                   // name x tuple of the four quarters
    std::array<i64,NAMES> names{};
    // derived
    std::array<i64,256> ql{};
    std::array<std::vector<i64>,LEVELS+1> q;    // place x tuple, given its role
    std::vector<i64> qt;                        // name x tuple

    static std::vector<Photo> open(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("no pictures at " + path);
        std::vector<Photo> out;
        uint8_t b[1 + D];
        while (f.read(reinterpret_cast<char*>(b), sizeof b)) {
            Photo p{b[0], {}};
            std::copy(b + 1, b + 1 + D, p.v.begin());
            out.push_back(p);
        }
        return out;
    }
    struct Parse { std::array<std::vector<uint8_t>,LEVELS+1> r; std::array<std::vector<int>,LEVELS+1> u; int whole = 0; };
    // Reads a picture upward: every tuple and the role it got.
    void rise(Parse& p, int level) const {
        int n = across(level), m = across(level - 1);
        p.u[level].resize(n * n);
        for (int i = 0; i < n * n; ++i) {
            int a = i / n * 2 * m + i % n * 2;
            auto& c = p.r[level - 1];
            p.u[level][i] = ((c[a] * R + c[a+1]) * R + c[a+m]) * R + c[a+m+1];
        }
    }
    Parse parse(const Raw& v, int upto = LEVELS) const {
        Parse p;
        p.r[0].resize(D);
        for (int i = 0; i < D; ++i) p.r[0][i] = uint8_t(leaf[v[i]]);
        for (int l = 1; l <= upto; ++l) {
            rise(p, l);
            p.r[l].resize(p.u[l].size());
            for (size_t i = 0; i < p.u[l].size(); ++i) p.r[l][i] = uint8_t(role[l][p.u[l][i]]);
        }
        if (upto == LEVELS) { auto& c = p.r[LEVELS]; p.whole = ((c[0] * R + c[1]) * R + c[2]) * R + c[3]; }
        return p;
    }
    // Rows over a class: counts, leaning on the product of the children's own shares.
    static void row(const int32_t* n, const int32_t* cls, const i64* parent, i64* out) {
        std::array<i128,R> total{}, mass{};
        std::vector<i64> base(T);
        std::array<std::array<i64,R>,4> one{};
        if (!parent) {
            i64 all = 0;
            for (int u = 0; u < T; ++u) if (n[u]) for (int j = 0, z = u; j < 4; ++j, z /= R) one[j][z % R] += n[u];
            for (int a = 0; a < R; ++a) all += one[0][a];
            for (int u = 0; u < T; ++u) {
                i128 b = i128(1) << 60;
                for (int j = 0, z = u; j < 4; ++j, z /= R) b = b * (one[j][z % R] + 1) / (all + R);
                base[u] = i64(b) + 1;
            }
            parent = base.data();
        }
        for (int u = 0; u < T; ++u) { int c = cls ? cls[u] : 0; total[c] += n[u]; mass[c] += parent[u]; }
        for (int u = 0; u < T; ++u) {
            int c = cls ? cls[u] : 0;
            i64 b = i64((i128(parent[u]) << ONE) / mass[c]);
            out[u] = std::max<i64>(1, i64(((i128(n[u]) << ONE) + i128(PRIOR) * b) / (total[c] + PRIOR)));
        }
    }
    void settle() {
        std::array<i64,R> t{}, k{};
        for (int v = 0; v < 256; ++v) { t[leaf[v]] += bytes[v]; ++k[leaf[v]]; }
        for (int v = 0; v < 256; ++v) ql[v] = i64((i128(bytes[v] * k[leaf[v]] + PRIOR) << ONE) / (i128(t[leaf[v]] + PRIOR) * k[leaf[v]]));
        for (int l = 1; l <= depth; ++l) {
            int P = places(l);
            std::vector<int32_t> all(T, 0);
            for (int p = 0; p < P; ++p) for (int u = 0; u < T; ++u) all[u] += count[l][size_t(p) * T + u];
            std::vector<i64> shared(T);
            row(all.data(), role[l].data(), nullptr, shared.data());
            q[l].resize(size_t(P) * T);
            if (P == 1) q[l] = shared;
            else parallel(P, [&](int p) { row(&count[l][size_t(p) * T], role[l].data(), shared.data(), &q[l][size_t(p) * T]); });
        }
        std::vector<int32_t> all(T, 0);
        for (int a = 0; a < NAMES; ++a) for (int u = 0; u < T; ++u) all[u] += top[size_t(a) * T + u];
        std::vector<i64> shared(T);
        row(all.data(), nullptr, nullptr, shared.data());
        qt.resize(size_t(NAMES) * T);
        for (int a = 0; a < NAMES; ++a) row(&top[size_t(a) * T], nullptr, shared.data(), &qt[size_t(a) * T]);
    }
    // The outside of a tuple: the nearest marks across its two inner borders.
    static int outside(const std::vector<uint8_t>& child, int level, int i) {
        int n = across(level), m = across(level - 1), r = i / n, c = i % n;
        int h = r * 2 * m + (c % 2 ? c * 2 - 1 : c * 2 + 2), v = (r % 2 ? r * 2 - 1 : r * 2 + 2) * m + c * 2;
        return child[h] * R + child[v];
    }
    enum How { Learned, Random, Flat };  // Flat: one level of parts only
    static Tree teach(const std::vector<Photo>& p, uint64_t seed, How how = Learned) {
        Tree t;
        if (how == Flat) t.depth = 1;
        int N = int(p.size());
        {   // byte roles: cut the 256 values where that helps forecast the next pixel
            Sheet s;
            s.F = 1;
            Rng g(seed);
            for (int e = 0; e < N; ++e) for (int k = 0; k < 60; ++k) {
                int i = g.below(D), j = i % 32 % 2 ? i - 1 : i + 1;
                Sym x[2] = {p[e].v[i], 0};
                s.add(x, p[e].v[j] / 4, uint32_t(e));
            }
            Law l("byte roles", 64, {"byte"});
            Growth w;
            w.most = 2 * R - 1;
            l.grow(s, seed, w);
            t.leaf = named(l);
            if (how == Random) { auto z = Alike::shuffled(std::vector<int>(t.leaf.begin(), t.leaf.end()), seed); std::copy(z.begin(), z.end(), t.leaf.begin()); }
        }
        for (auto& q : p) for (auto v : q.v) ++t.bytes[v];
        std::vector<Parse> all(N);
        for (int l = 1; l <= LEVELS; ++l) {
            parallel(N, [&](int e) { if (l == 1) all[e] = t.parse(p[e].v, 0); t.rise(all[e], l); });
            int n = across(l) * across(l), each = std::min(n, 40);
            Sheet s;
            s.F = 4;
            for (int e = 0; e < N; ++e) {
                Rng g(mix(seed, e * 8 + l));
                for (int k = 0; k < each; ++k) {
                    int i = each == n ? k : g.below(n), u = all[e].u[l][i];
                    Sym x[4] = {Sym(u / R / R / R), Sym(u / R / R % R), Sym(u / R % R), Sym(u % R)};
                    s.add(x, outside(all[e].r[l-1], l, i), uint32_t(e));
                }
            }
            Law w("tuple roles", R * R, {"upper left", "upper right", "lower left", "lower right"});
            Growth g;
            g.most = 2 * R - 1;
            g.pairs = 6;
            w.grow(s, mix(seed, l), g);
            t.role[l] = tuples(w);
            if (how == Random) { auto z = Alike::shuffled(std::vector<int>(t.role[l].begin(), t.role[l].end()), mix(seed, l)); t.role[l].assign(z.begin(), z.end()); }
            t.count[l].assign(size_t(places(l)) * T, 0);
            for (auto& a : all) {
                a.r[l].resize(n);
                for (int i = 0; i < n; ++i) {
                    ++t.count[l][size_t(places(l) > 1 ? i : 0) * T + a.u[l][i]];
                    a.r[l][i] = uint8_t(t.role[l][a.u[l][i]]);
                }
            }
        }
        t.top.assign(size_t(NAMES) * T, 0);
        for (int e = 0; e < N; ++e) {
            auto& c = all[e].r[LEVELS];
            ++t.top[size_t(p[e].name) * T + ((c[0] * R + c[1]) * R + c[2]) * R + c[3]];
            ++t.names[p[e].name];
        }
        t.settle();
        return t;
    }
    // Leaves of a law become roles, numbered from low child values to high.
    static std::vector<int> number(const Law& l, const std::vector<std::pair<i64,i64>>& sum) {
        std::vector<int> o, id(l.nodes.size(), -1);
        for (size_t i = 0; i < l.nodes.size(); ++i) if (l.nodes[i].kid[0] < 0) o.push_back(int(i));
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return i128(sum[a].first) * std::max<i64>(1, sum[b].second) < i128(sum[b].first) * std::max<i64>(1, sum[a].second); });
        for (size_t k = 0; k < o.size(); ++k) id[o[k]] = int(k);
        return id;
    }
    static std::array<int32_t,256> named(const Law& l) {
        std::vector<std::pair<i64,i64>> s(l.nodes.size());
        std::array<int32_t,256> out{};
        for (int v = 0; v < 256; ++v) { Sym x[2] = {Sym(v), 0}; int i = out[v] = l.leaf(x); s[i].first += v; ++s[i].second; }
        auto id = number(l, s);
        for (auto& o : out) o = id[o];
        return out;
    }
    static std::vector<int32_t> tuples(const Law& l) {
        std::vector<std::pair<i64,i64>> s(l.nodes.size());
        std::vector<int32_t> out(T);
        for (int u = 0; u < T; ++u) {
            Sym x[4] = {Sym(u / R / R / R), Sym(u / R / R % R), Sym(u / R % R), Sym(u % R)};
            int i = out[u] = l.leaf(x);
            s[i].first += x[0] + x[1] + x[2] + x[3];
            ++s[i].second;
        }
        auto id = number(l, s);
        for (auto& o : out) o = id[o];
        return out;
    }
    static i64 price(i64 q) { return (i64(ONE) << 16) - lg(uint64_t(q)); }
    // Exact cost of every original byte, given a name.
    i64 cost(const Raw& v, int name) const {
        auto p = parse(v);
        i64 b = 0;
        for (auto x : v) b += price(ql[x]);
        for (int l = 1; l <= depth; ++l) for (size_t i = 0; i < p.u[l].size(); ++i) b += price(q[l][size_t(places(l) > 1 ? i : 0) * T + p.u[l][i]]);
        if (depth == LEVELS) return b + price(qt[size_t(name) * T + p.whole]);
        for (auto r : p.r[1]) b += price(loose[r]);
        return b;
    }
    std::array<i64,R> loose{};  // flat version only: how often each role stands alone
    void loosen() {
        std::array<i64,R> n{};
        i64 t = 0;
        for (int u = 0; u < T; ++u) { n[role[1][u]] += count[1][u]; t += count[1][u]; }
        for (int r = 0; r < R; ++r) loose[r] = std::max<i64>(1, i64((i128(n[r] * R + PRIOR) << ONE) / (i128(t + PRIOR) * R)));
    }
    // What the visible pixels say about every node, from the bottom up. A hidden
    // subtree says one. Scales are kept apart, in 1/65536 bits.
    struct Inside { std::array<std::vector<std::array<i64,R>>,LEVELS+1> m; i64 scale = 0; };
    static void rescale(std::array<i64,R>& m, i64& scale) {
        i64 top = *std::max_element(m.begin(), m.end());
        if (top <= 0) throw std::runtime_error("no picture fits what is visible");
        int up = MSG - (63 - __builtin_clzll(uint64_t(top)));
        for (auto& v : m) v = up >= 0 ? v << up : v >> -up;
        scale += i64(up) * 65536;
    }
    Inside inside(const Raw& v, const std::vector<char>& known) const {
        Inside s;
        s.m[0].resize(D);
        for (int i = 0; i < D; ++i) {
            auto& m = s.m[0][i];
            if (!known[i]) { m.fill(i64(1) << MSG); continue; }
            m.fill(0);
            m[leaf[v[i]]] = ql[v[i]];
            s.scale += i64(ONE - MSG) * 65536;  // moving to message units
            rescale(m, s.scale);
        }
        for (int l = 1; l <= LEVELS; ++l) {
            int n = across(l), w = across(l - 1);
            s.m[l].resize(n * n);
            std::vector<i64> sc(n * n, 0);
            for (int i = 0; i < n * n; ++i) {
                int a = i / n * 2 * w + i % n * 2;
                const auto &A = s.m[l-1][a], &B = s.m[l-1][a+1], &C = s.m[l-1][a+w], &E = s.m[l-1][a+w+1];
                auto& m = s.m[l][i];
                auto flat = [](const std::array<i64,R>& x) { for (auto z : x) if (z != i64(1) << MSG) return false; return true; };
                if (flat(A) && flat(B) && flat(C) && flat(E)) { m.fill(i64(1) << MSG); continue; }
                m.fill(0);
                const i64* Q = &q[l][size_t(places(l) > 1 ? i : 0) * T];
                for (int x = 0; x < R; ++x) if (A[x]) for (int y = 0; y < R; ++y) if (B[y]) {
                    i64 ab = A[x] * B[y] >> MSG;
                    for (int z = 0; z < R; ++z) if (C[z]) {
                        i64 abc = ab * C[z] >> MSG;
                        if (abc) for (int k = 0; k < R; ++k) if (E[k]) {
                            int u = ((x * R + y) * R + z) * R + k;
                            m[role[l][u]] += i64(i128(Q[u]) * (abc * E[k] >> MSG) >> MSG);
                        }
                    }
                }
                sc[i] += i64(ONE - MSG) * 65536;
                rescale(m, sc[i]);
            }
            for (auto x : sc) s.scale += x;
        }
        return s;
    }
    // Shares of the four quarters at the top, for one name.
    std::vector<i64> crown(const Inside& s, int name) const {
        auto& m = s.m[LEVELS];
        std::vector<i64> w(T);
        for (int u = 0; u < T; ++u) {
            i64 a = m[0][u / R / R / R] * m[1][u / R / R % R] >> MSG, b = m[2][u / R % R] * m[3][u % R] >> MSG;
            w[u] = i64(i128(qt[size_t(name) * T + u]) * (a * b >> MSG) >> MSG);
        }
        return w;
    }
    std::array<int,NAMES> recognize(const Raw& v, const std::vector<char>& known) const {
        auto s = inside(v, known);
        std::array<i128,NAMES> z{};
        i128 t = 0;
        for (int a = 0; a < NAMES; ++a) { for (auto x : crown(s, a)) z[a] += x; z[a] *= names[a]; t += z[a]; }
        std::array<int,NAMES> out{};
        for (int a = 0; a < NAMES; ++a) out[a] = t ? int(z[a] * 1000 / t) : 333;
        return out;
    }
    static int pick(const std::vector<i64>& w, Rng& g) {
        i128 t = 0;
        for (auto x : w) t += x;
        if (t <= 0) throw std::runtime_error("nothing to draw from");
        i128 u = i128((unsigned __int128)(g.next()) * (unsigned __int128)(t) >> 64);
        size_t i = 0;
        while (u >= w[i]) u -= w[i++];
        return int(i);
    }
    // Sample everything hidden, from the name down to bytes. Visible bytes stay.
    Raw draw(int name, uint64_t seed, const Raw* v = nullptr, const std::vector<char>* known = nullptr) const {
        Rng g(seed);
        Raw blank{};
        std::vector<char> none(D, 0);
        auto s = inside(v ? *v : blank, known ? *known : none);
        std::array<std::vector<int>,LEVELS+1> r;
        int u = pick(crown(s, name), g);
        r[LEVELS] = {u / R / R / R, u / R / R % R, u / R % R, u % R};
        for (int l = LEVELS; l; --l) {
            int n = across(l), w = across(l - 1);
            r[l-1].resize(w * w);
            for (int i = 0; i < n * n; ++i) {
                int a = i / n * 2 * w + i % n * 2, at[4] = {a, a+1, a+w, a+w+1};
                const i64* Q = &q[l][size_t(places(l) > 1 ? i : 0) * T];
                std::vector<i64> z(T, 0);
                for (int t = 0; t < T; ++t) if (role[l][t] == r[l][i]) {
                    i64 b = s.m[l-1][at[0]][t / R / R / R] * s.m[l-1][at[1]][t / R / R % R] >> MSG, c = s.m[l-1][at[2]][t / R % R] * s.m[l-1][at[3]][t % R] >> MSG;
                    z[t] = i64(i128(Q[t]) * (b * c >> MSG) >> MSG);
                }
                int t = pick(z, g);
                for (int j = 3; j >= 0; --j, t /= R) r[l-1][at[j]] = t % R;
            }
        }
        Raw out{};
        for (int i = 0; i < D; ++i) {
            if (known && (*known)[i]) { out[i] = (*v)[i]; continue; }
            std::vector<i64> z(256, 0);
            for (int b = 0; b < 256; ++b) if (leaf[b] == r[0][i]) z[b] = ql[b];
            out[i] = uint8_t(pick(z, g));
        }
        return out;
    }
    void store(Memory& m) const {
        m.tables["parts, byte roles"].assign(leaf.begin(), leaf.end());
        m.tables["parts, byte counts"].assign(bytes.begin(), bytes.end());
        for (int l = 1; l <= LEVELS; ++l) { m.tables["parts, roles " + std::to_string(l)] = role[l]; m.tables["parts, counts " + std::to_string(l)] = count[l]; }
        m.tables["parts, whole"] = top;
        m.tables["parts, names"].assign(names.begin(), names.end());
    }
    static Tree from(const Memory& m) {
        Tree t;
        auto get = [&](const std::string& s, size_t n) -> const std::vector<int32_t>& {
            auto i = m.tables.find("parts, " + s);
            if (i == m.tables.end() || i->second.size() != n) throw std::runtime_error("this checkpoint has no picture parts");
            return i->second;
        };
        auto &a = get("byte roles", 256), &b = get("byte counts", 256), &c = get("names", NAMES);
        std::copy(a.begin(), a.end(), t.leaf.begin());
        std::copy(b.begin(), b.end(), t.bytes.begin());
        std::copy(c.begin(), c.end(), t.names.begin());
        for (int l = 1; l <= LEVELS; ++l) { t.role[l] = get("roles " + std::to_string(l), T); t.count[l] = get("counts " + std::to_string(l), size_t(places(l)) * T); }
        t.top = get("whole", size_t(NAMES) * T);
        t.settle();
        return t;
    }
};

// ---- a stream of bytes ------------------------------------------------------
// Forecast the next byte from the ones before. Each longer history leans on the
// shorter one for eight counts. Alike let a history it has never seen borrow
// from one spelled differently but used the same way.
struct Stream {
    static constexpr int LONG = 6, SOFT = 4;
    int roles = 0;
    std::vector<int32_t> role = std::vector<int32_t>(256, 0);
    struct Row { std::vector<std::pair<uint8_t,int32_t>> n; i64 total = 0; };
    std::unordered_map<uint64_t, Row> rows;
    static uint64_t key(int kind, int size, const uint8_t* end, const std::vector<int32_t>* map) {
        uint64_t k = 1;
        for (int i = 1; i <= size; ++i) k = k << 8 | (map ? uint64_t((*map)[end[-i]]) : end[-i]);
        return k << 8 | uint64_t(kind * 16 + size);  // seven bytes at most, so no two histories share a key
    }
    // Histories from least to most specific: nothing, one byte, roles, then bytes.
    template<class Go> void chain(const uint8_t* at, int past, Go go) const {
        go(key(0, 0, at, nullptr));
        if (past >= 1) go(key(0, 1, at, nullptr));
        if (roles) for (int k = 2; k <= SOFT; ++k) if (past >= k) go(key(1, k, at, &role));
        for (int k = 2; k <= LONG; ++k) if (past >= k) go(key(0, k, at, nullptr));
    }
    void learn(const std::string& s) {
        auto* b = reinterpret_cast<const uint8_t*>(s.data());
        for (size_t i = 0; i < s.size(); ++i)
            chain(b + i, int(std::min<size_t>(i, LONG)), [&](uint64_t k) {
                Row& r = rows[k];
                auto at = std::find_if(r.n.begin(), r.n.end(), [&](auto& q) { return q.first == b[i]; });
                if (at == r.n.end()) r.n.push_back({b[i], 1}); else ++at->second;
                ++r.total;
            });
    }
    void forecast(const uint8_t* at, int past, std::array<i64,256>& q) const {
        q.fill((i64(1) << 40) / 256);
        chain(at, past, [&](uint64_t k) {
            auto f = rows.find(k);
            if (f == rows.end()) return;
            i64 d = f->second.total + PRIOR;
            for (auto& v : q) v = v * PRIOR / d;
            for (auto& [c, n] : f->second.n) q[c] += (i64(n) << 40) / d;
        });
    }
    struct Score { double bits = 0; i64 right = 0, n = 0; };
    Score score(const std::string& s) const {
        auto* b = reinterpret_cast<const uint8_t*>(s.data());
        Score o;
        std::array<i64,256> q;
        for (size_t i = 0; i < s.size(); ++i) {
            forecast(b + i, int(std::min<size_t>(i, LONG)), q);
            i64 t = 0;
            for (auto v : q) t += v;
            o.bits += (lg(uint64_t(t)) - lg(uint64_t(std::max<i64>(1, q[b[i]])))) / 65536.0;
            o.right += std::max_element(q.begin(), q.end()) - q.begin() == b[i];
            ++o.n;
        }
        return o;
    }
    std::string go_on(std::string s, int more, uint64_t seed) const {
        Rng g(seed);
        size_t from = s.size();
        while (more--) {
            std::array<i64,256> q;
            forecast(reinterpret_cast<const uint8_t*>(s.data()) + s.size(), int(std::min<size_t>(s.size(), LONG)), q);
            s += char(Tree::pick(std::vector<i64>(q.begin(), q.end()), g));
        }
        return s.substr(from);
    }
    // Bytes alike when the same bytes come before and after them.
    static std::vector<int32_t> alike(const std::vector<std::string>& text, int want) {
        Alike::Table m(256, std::vector<i64>(512, 0));
        for (auto& s : text) for (size_t i = 1; i + 1 < s.size(); ++i) { ++m[uint8_t(s[i])][uint8_t(s[i-1])]; ++m[uint8_t(s[i])][256 + uint8_t(s[i+1])]; }
        auto r = Alike::merge(m, want);
        return {r.begin(), r.end()};
    }
};
}  // namespace v1
