// Pictures, through the same laws. A picture is one packet: its name, its kind,
// then its dials from strongest to weakest. Drawing reads the packet forward.
// Naming adds up the same numbers over every name and kind. Finishing keeps the
// known part and settles the rest until the whole agrees with one kind.
//
// Dials come from the shared-context operator itself. A picture is a row of
// counts: in each cell, so much light and so much dark. The patterns that
// D_r^-1 M D_c^-1 M^T carries from picture to picture, strongest first, are the
// dials; what no other cell shares is dropped. All of it in whole numbers.
#pragma once
#include "pend.h"

namespace v1 {
struct Pict {
    static constexpr int SIDE = 32, D = SIDE * SIDE, NAMES = 3, FULL = 127, FINE = 16;
    static constexpr int MID = 24, K = 2 * MID + 1, STEP = 3;  // a dial moves in thirds of its usual spread
    static constexpr int ONE = 14;                             // a pattern has length 2^14
    static constexpr int BACK = 24, F = 5 + BACK;
    struct Page { int name = 0; std::array<int16_t, D> v{}; };

    static std::vector<Page> open(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("no pictures at " + path);
        std::vector<Page> out;
        uint8_t b[1 + D];
        while (f.read(reinterpret_cast<char*>(b), sizeof b)) {
            Page p;
            p.name = b[0];
            for (int i = 0; i < D; ++i) p.v[i] = b[1 + i] / 2;
            out.push_back(p);
        }
        return out;
    }
    static Page mirror(const Page& p) {
        Page q = p;
        for (int r = 0; r < SIDE; ++r) for (int c = 0; c < SIDE; ++c) q.v[r*SIDE + c] = p.v[r*SIDE + SIDE-1-c];
        return q;
    }
    static i64 root(i128 n) {
        i128 r = 0;
        for (int b = 62; b >= 0; --b) { i128 t = r | (i128(1) << b); if (t * t <= n) r = t; }
        return i64(r);
    }
    static i64 over(i64 a, i64 d) { return a >= 0 ? (a + d/2) / d : -((-a + d/2) / d); }

    struct Branch { int up = -1, kid[2] = {-1, -1}, n = 0, name = 0; };
    int dials = 0, fuzz = 1;            // fuzz: usual size of what the dials leave out, per cell
    std::vector<int32_t> mean, worth;   // per cell: usual light, and the weight D_c^-1 gives it
    std::vector<int32_t> pattern;       // dial x cell
    std::vector<int32_t> spread;        // per dial
    std::vector<Branch> b;              // one tree of kinds under each name
    std::vector<i64> sum;               // branch x dial
    std::vector<int32_t> recall, loose; // derived: kind's usual dials; how far members stray
    std::vector<i64> stray;             // branch x dial, total distance from the parent recall
    std::vector<int> leaves;

    std::vector<int32_t> look(const Page& p) const {  // cells, weighed
        std::vector<int32_t> z(D);
        for (int c = 0; c < D; ++c) z[c] = int32_t(i64(p.v[c] * FINE - mean[c]) * worth[c] >> 8);
        return z;
    }
    std::vector<int32_t> dial(const std::vector<int32_t>& z) const {
        std::vector<int32_t> a(dials);
        for (int k = 0; k < dials; ++k) {
            i64 s = 0;
            for (int c = 0; c < D; ++c) s += i64(z[c]) * pattern[size_t(k) * D + c];
            a[k] = int32_t(over(s, 1 << ONE));
        }
        return a;
    }
    std::vector<int32_t> cells(const std::vector<int32_t>& a) const {
        std::vector<i64> s(D, 0);
        for (int k = 0; k < dials; ++k) for (int c = 0; c < D; ++c) s[c] += i64(a[k]) * pattern[size_t(k) * D + c];
        std::vector<int32_t> z(D);
        for (int c = 0; c < D; ++c) z[c] = int32_t(over(s[c], 1 << ONE));
        return z;
    }
    std::vector<int32_t> turn(const Page& p) const { return dial(look(p)); }  // the dials a picture shows
    Page show(const std::vector<int32_t>& a, int name = 0) const {              // the picture the dials show
        Page p;
        p.name = name;
        auto z = cells(a);
        for (int c = 0; c < D; ++c) p.v[c] = int16_t(std::max<i64>(0, std::min<i64>(FULL, over(mean[c] + i64(z[c]) * 256 / worth[c], FINE))));
        return p;
    }

    // The strongest patterns the pictures share.
    void tune(const std::vector<Page>& p, int want, uint64_t seed, bool scramble) {
        int N = int(p.size());
        dials = want;
        mean.assign(D, 0);
        worth.assign(D, 0);
        std::vector<int32_t> z(size_t(D) * N);
        parallel(D, [&](int c) {
            i64 m = 0, T = i64(N) * FULL;
            for (auto& q : p) m += q.v[c];
            mean[c] = int32_t(over(m * FINE, N));
            worth[c] = int32_t(root((i128(T) * T << 14) / (i128(m + 1) * (T - m + 1))));
            std::vector<int> who(N);
            for (int e = 0; e < N; ++e) who[e] = e;
            if (scramble) { Rng g(mix(seed, c)); for (int e = N; e > 1; --e) std::swap(who[e-1], who[g.below(e)]); }
            for (int e = 0; e < N; ++e) z[size_t(c) * N + e] = int32_t(i64(p[who[e]].v[c] * FINE - mean[c]) * worth[c] >> 8);
        });
        std::vector<i64> C(size_t(D) * D);
        parallel(D, [&](int a) {
            for (int c = 0; c <= a; ++c) {
                const int32_t *x = &z[size_t(a) * N], *y = &z[size_t(c) * N];
                i64 t = 0;
                for (int e = 0; e < N; ++e) t += i64(x[e]) * y[e];
                C[size_t(a) * D + c] = t;
            }
        });
        i64 big = 1;
        for (int a = 0; a < D; ++a) for (int c = 0; c <= a; ++c) { C[size_t(c)*D + a] = C[size_t(a)*D + c]; big = std::max(big, std::abs(C[size_t(a)*D + c])); }
        int down = 0;
        while ((big >> down) >= (1 << 30)) ++down;
        std::vector<int32_t> S(C.size());
        for (size_t i = 0; i < C.size(); ++i) S[i] = int32_t(C[i] >> down);
        Rng g(seed);
        pattern.resize(size_t(dials) * D);
        for (auto& q : pattern) q = g.below(1025) - 512;
        std::vector<i64> y(pattern.size());
        for (int round = 0; round < 60; ++round) {
            parallel(dials, [&](int k) {
                i64 top = 1;
                for (int a = 0; a < D; ++a) {
                    i64 s = 0;
                    for (int c = 0; c < D; ++c) s += i64(S[size_t(a)*D + c]) * pattern[size_t(k)*D + c];
                    y[size_t(k)*D + a] = s;
                    top = std::max(top, std::abs(s));
                }
                for (int a = 0; a < D; ++a) y[size_t(k)*D + a] = i64(i128(y[size_t(k)*D + a]) * (1 << 20) / top);
            });
            for (int k = 0; k < dials; ++k) {  // each keeps only what stronger ones do not carry
                i64* q = &y[size_t(k) * D];
                for (int j = 0; j < k; ++j) {
                    const int32_t* o = &pattern[size_t(j) * D];
                    i64 s = 0;
                    for (int c = 0; c < D; ++c) s += q[c] * o[c];
                    s >>= ONE;
                    for (int c = 0; c < D; ++c) q[c] -= s * o[c] >> ONE;
                }
                i128 n = 0;
                for (int c = 0; c < D; ++c) n += i128(q[c]) * q[c];
                i64 len = std::max<i64>(1, root(n));
                for (int c = 0; c < D; ++c) pattern[size_t(k)*D + c] = int32_t(over(q[c] * (1 << ONE), len));
            }
        }
    }

    // One settled pass of the shared-context operator over a set of pieces.
    // Contexts are (place, light), read at two offsets so close shades overlap.
    static std::vector<char> halves(const std::vector<int32_t>& x, int D, const std::vector<int>& who, uint64_t seed) {
        constexpr int TONES = 10;
        int n = int(who.size());
        i64 spread = 0;
        for (int i : who) for (int c = 0; c < D; ++c) spread += std::abs(int(x[size_t(i) * D + c]));
        int w = std::max<int>(2, int(spread / (i64(n) * D)));  // one tone is one typical deviation
        std::vector<Sym> ctx(size_t(n) * D * 2);
        std::vector<int> count(D * TONES * 2);
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < D * 2; ++c) {
                int q = x[size_t(who[i]) * D + c / 2] + w * TONES / 2 + (c & 1) * w / 2;
                int t = std::max(0, std::min(TONES - 1, q / w));
                ctx[size_t(i) * D * 2 + c] = Sym(t);
                ++count[c * TONES + t];
            }
        Rng g(seed);
        std::vector<i64> v(n), next(n), z(count.size());
        for (auto& q : v) q = (i64(g.below(1 << 20)) - (1 << 19)) * 16;
        for (int round = 0; round < 24; ++round) {
            std::fill(z.begin(), z.end(), 0);
            i64 all = 0, top = 1, mean = 0;
            for (int i = 0; i < n; ++i) {
                all += v[i];
                for (int c = 0; c < D * 2; ++c) z[c * TONES + ctx[size_t(i) * D * 2 + c]] += v[i];
            }
            for (size_t k = 0; k < z.size(); ++k) z[k] = z[k] * 64 / (count[k] + PRIOR);
            for (int i = 0; i < n; ++i) {
                next[i] = 0;
                for (int c = 0; c < D * 2; ++c) next[i] += z[c * TONES + ctx[size_t(i) * D * 2 + c]];
                mean += next[i];
            }
            mean /= n;
            for (auto& q : next) { q -= mean; top = std::max(top, q < 0 ? -q : q); }
            for (int i = 0; i < n; ++i) v[i] = i64(i128(next[i]) * (1 << 24) / top);
        }
        std::vector<i64> s = v;
        std::nth_element(s.begin(), s.begin() + n / 2, s.end());
        i64 low = std::count_if(v.begin(), v.end(), [](i64 q) { return q <= 0; });
        i64 cut = low < n / 5 || low > n - n / 5 ? s[n / 2] : 0;  // never leave a sliver
        std::vector<char> side(n);
        for (int i = 0; i < n; ++i) side[i] = v[i] > cut;
        return side;
    }

    void settle() {
        leaves.clear();
        recall.assign(b.size() * dials, 0);
        loose.assign(b.size() * dials, 0);
        for (size_t i = 0; i < b.size(); ++i) {
            if (b[i].kid[0] < 0) leaves.push_back(int(i));
            for (int k = 0; k < dials; ++k) {
                size_t at = i * dials + k, up = b[i].up < 0 ? 0 : size_t(b[i].up) * dials + k;
                recall[at] = int32_t(over(sum[at] + PRIOR * (b[i].up < 0 ? 0 : recall[up]), b[i].n + PRIOR));
                loose[at] = int32_t(over(stray[at] + PRIOR * (b[i].up < 0 ? spread[k] : loose[up]), b[i].n + PRIOR));
            }
        }
    }
    void kinds(const std::vector<Page>& p, const std::vector<std::vector<int32_t>>& a, int each, int least,
               uint64_t seed, std::vector<int>& home, bool scramble) {
        int N = int(p.size()), S = std::min(dials, 48);
        std::vector<int32_t> x(size_t(N) * S);
        for (int e = 0; e < N; ++e) for (int k = 0; k < S; ++k) x[size_t(e)*S + k] = a[e][k];
        b.assign(NAMES, Branch{});
        std::vector<std::vector<int>> in(NAMES);
        std::set<int> whole;  // groups the operator cannot tell apart stay as they are
        for (int i = 0; i < NAMES; ++i) b[i].name = i;
        for (int e = 0; e < N; ++e) in[p[e].name].push_back(e);
        for (int count = NAMES; count < each * NAMES;) {  // the biggest groups branch first
            std::vector<int> ready;
            for (size_t i = 0; i < b.size(); ++i) if (b[i].kid[0] < 0 && int(in[i].size()) >= least && !whole.count(int(i))) ready.push_back(int(i));
            if (ready.empty()) break;
            std::sort(ready.begin(), ready.end(), [&](int q, int r) { return in[q].size() != in[r].size() ? in[q].size() > in[r].size() : q < r; });
            size_t big = in[ready[0]].size();
            while (ready.size() > 1 && in[ready.back()].size() * 2 < big) ready.pop_back();
            if (int(ready.size()) > each * NAMES - count) ready.resize(each * NAMES - count);
            std::vector<std::vector<char>> side(ready.size());
            parallel(int(ready.size()), [&](int k) {
                side[k] = halves(x, S, in[ready[k]], mix(seed, ready[k]));
                if (scramble) { Rng g(mix(seed, 9 + ready[k])); for (size_t i = side[k].size(); i > 1; --i) std::swap(side[k][i-1], side[k][g.below(int(i))]); }
            });
            for (size_t k = 0; k < ready.size(); ++k) {
                auto ones = std::count(side[k].begin(), side[k].end(), 1);
                if (!ones || ones == i64(side[k].size())) { whole.insert(ready[k]); continue; }
                ++count;
                int q = int(b.size());
                b.resize(q + 2);
                in.resize(q + 2);
                for (int s = 0; s < 2; ++s) { b[q+s].up = ready[k]; b[q+s].name = b[ready[k]].name; b[ready[k]].kid[s] = q + s; }
                for (size_t i = 0; i < side[k].size(); ++i) in[q + side[k][i]].push_back(in[ready[k]][i]);
                in[ready[k]].clear();
            }
        }
        home.assign(N, 0);
        sum.assign(b.size() * dials, 0);
        stray.assign(b.size() * dials, 0);
        for (size_t i = 0; i < in.size(); ++i) for (int e : in[i]) {
            home[e] = int(i);
            for (int q = int(i); q >= 0; q = b[q].up) { ++b[q].n; for (int k = 0; k < dials; ++k) sum[size_t(q)*dials + k] += a[e][k]; }
        }
        settle();
        for (int e = 0; e < N; ++e) for (int q = home[e]; q >= 0; q = b[q].up)
            for (int k = 0; k < dials; ++k) stray[size_t(q)*dials + k] += std::abs(a[e][k] - recall[size_t(q)*dials + k]);
        settle();
    }
    // What a kind recalls once one picture (and its mirror, if here) is taken out.
    void without(int leaf, const std::vector<const std::vector<int32_t>*>& own, std::vector<int32_t>& out) const {
        int path[64], d = 0;
        for (int i = leaf; i >= 0; i = b[i].up) path[d++] = i;
        out.assign(dials, 0);
        for (int k = 0; k < dials; ++k) {
            i64 m = 0;
            for (int j = d - 1; j >= 0; --j) {
                i64 s = sum[size_t(path[j]) * dials + k];
                for (auto* o : own) s -= (*o)[k];
                m = over(s + PRIOR * m, b[path[j]].n - i64(own.size()) + PRIOR);
            }
            out[k] = int32_t(m);
        }
    }
    static std::vector<std::string> fields() {
        std::vector<std::string> f{"name", "recalled dial", "how loose the kind is", "dial above", "size of the kind"};
        for (int i = 0; i < BACK; ++i) f.push_back("surprise on dial -" + std::to_string(i + 1));
        return f;
    }
    int unit(int k) const { return std::max(1, spread[k] / STEP); }
    static Sym cap(i64 v) { return Sym(std::max<i64>(0, std::min<i64>(255, v + 128))); }
    // surprise[]: how far earlier dials sat from what the kind recalls.
    void context(int k, int kind, const int32_t* expect, const int* surprise, Sym* x) const {
        x[0] = Sym(b[kind].name);
        x[1] = cap(expect[k] * 4LL / unit(k));
        x[2] = Sym(std::min<i64>(255, loose[size_t(kind)*dials + k] * 16LL / unit(k)));
        x[3] = k ? cap(expect[k-1] * 4LL / unit(k-1)) : 128;
        x[4] = Sym(std::min(255, b[kind].n));
        for (int i = 0; i < BACK; ++i) x[5 + i] = k > i ? Sym(surprise[k-1-i]) : Sym(MID);
    }
    int code(int k, int32_t a, int32_t expect) const { return int(std::max<i64>(0, std::min<i64>(K - 1, over(a - expect, unit(k)) + MID))); }
    static std::string law(int k) { return "dial " + std::to_string(k); }

    static bool reads(const Node& n, int slot) {
        return n.kid[0] >= 0 && (n.test.a == slot || (n.test.kind > 1 && n.test.b == slot));
    }
    // Every answer a law could give about one slot, for each setting of it,
    // against every value its partner in a paired question could have.
    static void probe(const Law& l, int slot, std::vector<std::vector<bool>>& bit) {
        for (auto& n : l.nodes) {
            if (!reads(n, slot)) continue;
            int other = n.test.a == slot ? n.test.b : n.test.a;
            for (int o = 0, end = n.test.kind < 2 ? 1 : other < 5 ? 256 : K; o < end; ++o) {
                Sym x[F + 4] = {};
                x[other] = Sym(o);
                for (int c = 0; c < K; ++c) { x[slot] = Sym(c); bit[c].push_back(passes(n.test, x)); }
            }
        }
    }
    // The swap rule on dials. Two settings of dial k are interchangeable for
    // forecasting when every later law that can still read dial k answers all of
    // its questions the same way for both, whatever else is true. Then the whole
    // rest of the forecast agrees. It says nothing about light: the drawing keeps
    // its own setting. A sufficient test, so a difference proves nothing.
    std::vector<int> swaps(const Memory& m, int k) const {
        std::vector<std::vector<bool>> bit(K);
        for (int j = k + 1; j < std::min(dials, k + 1 + BACK); ++j) probe(m[law(j)], 5 + j - k - 1, bit);
        std::map<std::vector<bool>, int> seen;
        std::vector<int> group(K);
        for (int c = 0; c < K; ++c) group[c] = seen.insert({bit[c], int(seen.size())}).first->second;
        return group;
    }

    // broken: 1 shuffles which picture each cell came from; 2 shuffles the kinds.
    void teach(Memory& m, const std::vector<Page>& photos, uint64_t seed, int want, int each, int broken = 0) {
        std::array<int,NAMES> have{};
        for (auto& q : photos) {
            if (q.name < 0 || q.name >= NAMES) throw std::runtime_error("a training picture has an unknown name: " + std::to_string(q.name));
            ++have[q.name];
        }
        for (int i = 0; i < NAMES; ++i) if (!have[i]) throw std::runtime_error("no training pictures for name " + std::to_string(i));
        int n = int(photos.size()), N = 2 * n;
        std::vector<Page> p = photos;
        for (auto& q : photos) p.push_back(mirror(q));
        tune(p, want, seed, broken == 1);
        std::vector<std::vector<int32_t>> a(N);
        parallel(64, [&](int w) { for (int e = w; e < N; e += 64) a[e] = turn(p[e]); });
        spread.assign(dials, 1);
        for (int k = 0; k < dials; ++k) { i128 s = 0; for (auto& q : a) s += i128(q[k]) * q[k]; spread[k] = int32_t(std::max<i64>(1, root(s / N))); }
        std::vector<i64> left(64, 0);
        parallel(64, [&](int w) {
            for (int e = w; e < N; e += 64) {
                auto z = look(p[e]);
                for (auto q : z) left[w] += i64(q) * q;
                for (auto q : a[e]) left[w] -= i64(q) * q;
            }
        });
        i128 all = 0;
        for (auto q : left) all += q;
        fuzz = int(std::max<i64>(1, root(all / (i128(N) * D))));
        std::vector<int> home;
        kinds(p, a, each, 60, seed, home, broken == 2);
        std::vector<std::vector<int32_t>> want_(N);
        std::vector<std::vector<int>> off(N);
        parallel(64, [&](int w) {
            for (int e = w; e < N; e += 64) {
                int twin = e < n ? e + n : e - n;
                std::vector<const std::vector<int32_t>*> own{&a[e]};
                if (home[twin] == home[e]) own.push_back(&a[twin]);
                without(home[e], own, want_[e]);
                off[e].resize(dials);
                for (int k = 0; k < dials; ++k) off[e][k] = code(k, a[e][k], want_[e][k]);
            }
        });
        std::vector<Law> l(dials);
        parallel(dials, [&](int k) {
            l[k] = Law(law(k), K, fields());
            Sheet s;
            s.F = F;
            Sym x[F + 4];
            for (int e = 0; e < N; ++e) { context(k, home[e], want_[e].data(), off[e].data(), x); s.add(x, off[e][k], uint32_t(e % n)); }
            l[k].grow(s, seed);
        });
        for (auto& q : l) m.add(std::move(q));
        m.facts["pictures"] = n;
        m.facts["picture dials"] = dials;
        m.facts["picture kinds"] = i64(leaves.size());
        store(m);
    }
    void store(Memory& m) const {
        m.tables["picture cells"] = mean;
        m.tables["picture weights"] = worth;
        m.tables["picture patterns"] = pattern;
        m.tables["picture spread"] = spread;
        m.tables["picture recall"] = recall;
        m.tables["picture looseness"] = loose;
        m.tables["picture fuzz"] = {fuzz};
        auto& t = m.tables["picture tree"];
        t.clear();
        for (auto& q : b) t.insert(t.end(), {q.up, q.kid[0], q.kid[1], q.n, q.name});
    }
    static Pict from(const Memory& m) {
        if (!m.tables.count("picture tree")) throw std::runtime_error("this checkpoint has not seen pictures");
        Pict p;
        p.mean = m.tables.at("picture cells");
        p.worth = m.tables.at("picture weights");
        p.pattern = m.tables.at("picture patterns");
        p.spread = m.tables.at("picture spread");
        p.recall = m.tables.at("picture recall");
        p.loose = m.tables.at("picture looseness");
        p.fuzz = m.tables.at("picture fuzz").at(0);
        p.dials = int(p.spread.size());
        auto& t = m.tables.at("picture tree");
        for (size_t i = 0; i + 4 < t.size(); i += 5) p.b.push_back({t[i], {t[i+1], t[i+2]}, t[i+3], t[i+4]});
        for (size_t i = 0; i < p.b.size(); ++i) {
            if (p.b[i].n <= 0) throw std::runtime_error("this checkpoint has an empty picture kind: train again");
            if (p.b[i].kid[0] < 0) p.leaves.push_back(int(i));
        }
        return p;
    }
};

// Work that need not be repeated while a trained model is only being read.
// For each kind and dial, base is the leaf reached when every earlier dial sits
// where the kind expects it. alert[k][c] marks which of the next 24 dials could
// tell setting c of dial k from the expected one. When no earlier dial has
// raised an alert, the swap rule proves the forecast is the base row, so it is
// read directly. Rebuild after any change to the laws or kinds.
struct Quick {
    enum Mode { Original, Prepared, Literal, Swaps };
    std::vector<int> ordinal;                    // branch to leaf number
    std::vector<int32_t> base;                   // leaf x dial, node reached
    std::vector<Sym> fixed;                      // leaf x dial x 5, fields that never change
    std::vector<uint32_t> literal, swaps;        // dial x setting
    std::vector<std::vector<int32_t>> price;     // per law, node x setting, bits
    std::vector<i64> prior;                      // per leaf
    Quick() = default;
    Quick(const Pict& f, const std::vector<const Law*>& dial) {
        int L = int(f.leaves.size()), D = f.dials, K = Pict::K;
        ordinal.assign(f.b.size(), -1);
        base.resize(size_t(L) * D);
        fixed.resize(size_t(L) * D * 5);
        std::vector<int> calm(D, Pict::MID);
        for (int g = 0; g < L; ++g) {
            int kind = f.leaves[g];
            ordinal[kind] = g;
            prior.push_back(lg(uint64_t(f.b[0].n + f.b[1].n + f.b[2].n)) - lg(uint64_t(f.b[kind].n)));
            for (int j = 0; j < D; ++j) {
                Sym x[Pict::F + 4];
                f.context(j, kind, &f.recall[size_t(kind) * D], calm.data(), x);
                base[size_t(g) * D + j] = dial[j]->leaf(x);
                std::copy(x, x + 5, &fixed[(size_t(g) * D + j) * 5]);
            }
        }
        for (auto* l : dial) {
            price.emplace_back(l->q.size());
            for (size_t i = 0; i < l->q.size(); ++i) price.back()[i] = int32_t(bits(l->q[i]));
        }
        literal.assign(size_t(D) * K, 0);
        swaps.assign(size_t(D) * K, 0);
        for (int k = 0; k < D; ++k)
            for (int j = k + 1; j < std::min(D, k + 1 + Pict::BACK); ++j) {
                std::vector<std::vector<bool>> bit(K);
                Pict::probe(*dial[j], 5 + j - k - 1, bit);
                for (int c = 0; c < K; ++c) {
                    uint32_t warn = 1u << (j - k - 1);
                    if (c != Pict::MID && !bit[c].empty()) literal[size_t(k) * K + c] |= warn;
                    if (bit[c] != bit[Pict::MID]) swaps[size_t(k) * K + c] |= warn;
                }
            }
    }
    size_t tables() const { return ordinal.size() * 4 + base.size() * 4 + fixed.size() + swaps.size() * 4; }
    size_t prices() const { size_t s = prior.size() * 8; for (auto& p : price) s += p.size() * 4; return s; }
};

// The one packet, read in every direction.
struct Eye {
    using Page = Pict::Page;
    const Pict& f;
    std::vector<const Law*> dial;
    Quick quick;
    Quick::Mode mode;
    Eye(const Memory& m, const Pict& p, Quick::Mode how = Quick::Swaps) : f(p), mode(how) {
        for (int k = 0; k < f.dials; ++k) dial.push_back(&m[Pict::law(k)]);
        if (mode != Quick::Original) quick = Quick(f, dial);
    }
    // One walk down the dials of a kind. choose(k, node) names the setting.
    // trail, if given, receives the leaf used at each dial, plus one if looked up.
    template<class C> void walk(int kind, int* off, C choose, std::vector<std::array<int,2>>* trail = nullptr) const {
        size_t g = size_t(quick.ordinal[kind]) * f.dials;
        const auto& table = mode == Quick::Swaps ? quick.swaps : quick.literal;
        bool always = mode == Quick::Prepared;
        uint32_t pending = 0;
        for (int k = 0; k < f.dials; ++k) {
            int node = quick.base[g + k];
            bool look = always || (pending & 1u);
            if (look) {
                Sym x[Pict::F + 4];
                std::copy(&quick.fixed[(g + k) * 5], &quick.fixed[(g + k) * 5] + 5, x);
                for (int i = 0; i < Pict::BACK; ++i) x[5 + i] = k > i ? Sym(off[k-1-i]) : Sym(Pict::MID);
                node = dial[k]->leaf(x);
            }
            if (trail) trail->push_back({node, look});
            int c = off[k] = choose(k, node);
            pending = (pending >> 1) | table[size_t(k) * Pict::K + c];
        }
    }
    i64 cost(const std::vector<int32_t>& a, int kind, std::vector<std::array<int,2>>* trail = nullptr) const {
        const int32_t* e = &f.recall[size_t(kind) * f.dials];
        static thread_local std::vector<int> off;
        off.assign(f.dials, 0);
        if (mode != Quick::Original) {
            i64 t = quick.prior[quick.ordinal[kind]];
            walk(kind, off.data(), [&](int k, int node) {
                int c = f.code(k, a[k], e[k]);
                t += quick.price[k][size_t(node) * Pict::K + c];
                return c;
            }, trail);
            return t;
        }
        i64 t = lg(uint64_t(f.b[0].n + f.b[1].n + f.b[2].n)) - lg(uint64_t(f.b[kind].n));
        Sym x[Pict::F + 4];
        for (int k = 0; k < f.dials; ++k) {
            f.context(k, kind, e, off.data(), x);
            off[k] = f.code(k, a[k], e[k]);
            auto row = dial[k]->ask(x);
            if (trail) trail->push_back({int((row - dial[k]->q.data()) / Pict::K), 1});
            t += bits(row[off[k]]);
        }
        return t;
    }
    struct Reading {
        std::array<int,Pict::NAMES> belief{}; i64 cost = 0; int kind = 0;
        bool operator==(const Reading& o) const { return belief == o.belief && cost == o.cost && kind == o.kind; }
    };
    Reading read(const std::vector<int32_t>& a) const {
        std::vector<i64> c;
        for (int q : f.leaves) c.push_back(cost(a, q));
        Reading r;
        size_t best = std::min_element(c.begin(), c.end()) - c.begin();
        r.kind = f.leaves[best];
        r.cost = c[best];
        std::array<i64,Pict::NAMES> w{};
        i64 s = 0;
        for (size_t i = 0; i < c.size(); ++i) { i64 q = weight(c[i] - r.cost); w[f.b[f.leaves[i]].name] += q; s += q; }
        for (int n = 0; n < Pict::NAMES; ++n) r.belief[n] = int(w[n] * 1000 / s);
        return r;
    }
    std::vector<int32_t> imagine(int name, Rng& g, int* chosen = nullptr) const {
        int u = g.below(f.b[name].n), kind = name;
        for (int q : f.leaves) if (f.b[q].name == name) { kind = q; if (u < f.b[q].n) break; u -= f.b[q].n; }
        if (chosen) *chosen = kind;
        const int32_t* e = &f.recall[size_t(kind) * f.dials];
        std::vector<int32_t> a(f.dials);
        std::vector<int> off(f.dials);
        if (mode != Quick::Original)
            walk(kind, off.data(), [&](int k, int node) { return dial[k]->pick(&dial[k]->q[size_t(node) * Pict::K], g); });
        else for (int k = 0; k < f.dials; ++k) {
            Sym x[Pict::F + 4];
            f.context(k, kind, e, off.data(), x);
            off[k] = dial[k]->draw(x, g);
        }
        for (int k = 0; k < f.dials; ++k) a[k] = e[k] + (off[k] - Pict::MID) * f.unit(k);
        return a;
    }
    // calm: how far to stray from the kind, in quarters. 4 is a true sample.
    Page draw(int name, uint64_t seed, int calm = 4) const {
        Rng g(seed);
        int kind = 0;
        auto a = imagine(name, g, &kind);
        const int32_t* e = &f.recall[size_t(kind) * f.dials];
        for (int k = 0; k < f.dials; ++k) a[k] = e[k] + (a[k] - e[k]) * calm / 4;
        return f.show(a, name);
    }
    // Keep the known cells. The rest is whatever the dials then show, and each
    // dial is trusted only as far as it usually rises above the fuzz; beyond
    // that it stays where the kind expects it.
    Page finish(Page p, const std::vector<char>& known, int rounds = 60, std::vector<Reading>* reads = nullptr) const {
        std::vector<int32_t> z = f.look(p), y(Pict::D), e(f.dials, 0), a(f.dials);
        for (int c = 0; c < Pict::D; ++c) if (!known[c]) z[c] = 0;
        for (int i = 0; i < rounds; ++i) {
            a = f.dial(z);
            if (i % 10 == 9) {
                auto q = read(a);
                if (reads) reads->push_back(q);
                e.assign(&f.recall[size_t(q.kind) * f.dials], &f.recall[size_t(q.kind) * f.dials] + f.dials);
            }
            for (int k = 0; k < f.dials; ++k) {
                i64 s = i64(f.spread[k]) * f.spread[k], n = i64(f.fuzz) * f.fuzz;
                a[k] = int32_t(e[k] + i128(a[k] - e[k]) * s / (s + n));
            }
            y = f.cells(a);
            for (int c = 0; c < Pict::D; ++c) if (!known[c]) z[c] = y[c];
        }
        Page q = f.show(a);
        for (int c = 0; c < Pict::D; ++c) if (!known[c]) p.v[c] = q.v[c];
        return p;
    }
};

// The first place two ways of reading the same model disagree, or nothing.
inline std::string differ(const Eye& a, const Eye& b, const Pict::Page& p, const std::vector<char>& known) {
    const Pict& f = a.f;
    auto t = f.turn(p);
    for (int kind : f.leaves) {
        std::vector<std::array<int,2>> x, y;
        i64 c = a.cost(t, kind, &x), d = b.cost(t, kind, &y);
        for (int k = 0; k < f.dials; ++k) {
            auto r = &a.dial[k]->q[size_t(x[k][0]) * Pict::K], s = &b.dial[k]->q[size_t(y[k][0]) * Pict::K];
            if (x[k][0] != y[k][0] || !std::equal(r, r + Pict::K, s)) return "forecast of dial " + std::to_string(k) + ", kind " + std::to_string(kind);
        }
        if (c != d) return "cost of kind " + std::to_string(kind);
    }
    if (!(a.read(t) == b.read(t))) return "reading";
    std::vector<Eye::Reading> r, s;
    auto h = a.finish(p, known, 60, &r), g = b.finish(p, known, 60, &s);
    if (!(r == s)) return "a reading while finishing";
    if (h.v != g.v) return "a finished picture";
    return "";
}
inline std::string differ(const Eye& a, const Eye& b, int name, uint64_t seed) {
    Rng g(seed), h(seed);
    int p = 0, q = 0;
    if (a.imagine(name, g, &p) != b.imagine(name, h, &q) || p != q) return "drawn dials";
    if (g.s != h.s) return "random numbers used";
    for (int calm : {3, 4}) if (a.draw(name, seed, calm).v != b.draw(name, seed, calm).v) return "drawn pixels";
    return "";
}
}  // namespace v1
