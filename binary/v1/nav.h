// First-person navigation. At each sample the model has the last two camera
// and sound samples and the buttons planned for the next 16 decisions. It
// forecasts whether each inner part of the view gets darker, stays or gets
// brighter. Photos may lend the relation between patterns, through a link.
#pragma once
#include "memory.h"
#include "pict.h"

namespace v1 {
struct Nav {
    static constexpr int VIEW = 40, PLAN = 18, STEP = 3, TURNS = 3, PATTERNS = 81;
    struct Shot { int at = 0; bool whole = false, due = false; std::array<Sym,VIEW> v{}; std::array<Sym,PLAN> plan{}; };
    struct Start { uint32_t id = 0; int trial = 0; std::vector<Shot> shots; };

    static std::vector<Start> open(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("no navigation at " + path);
        std::vector<Start> out;
        uint8_t h[6];
        while (f.read(reinterpret_cast<char*>(h), 6)) {
            Start s;
            s.id = h[0] | h[1] << 8 | h[2] << 16 | uint32_t(h[3]) << 24;
            s.trial = h[4];
            for (int i = 0; i < h[5]; ++i) {
                uint8_t b[4 + VIEW + PLAN];
                if (!f.read(reinterpret_cast<char*>(b), sizeof b)) throw std::runtime_error("navigation file cut short");
                Shot q;
                q.at = b[0] | b[1] << 8;
                q.whole = b[2];
                q.due = b[3];
                std::copy(b + 4, b + 4 + VIEW, q.v.begin());
                std::copy(b + 4 + VIEW, b + sizeof b, q.plan.begin());
                for (int c = 0; c < 32; ++c) q.v[c] /= 2;  // light, 0 to 127
                s.shots.push_back(q);
            }
            out.push_back(std::move(s));
        }
        return out;
    }
    static int sign(int d) { return d < -STEP ? 0 : d > STEP ? 2 : 1; }
    static int turn(const Shot& s) {  // left, none, right
        int r = s.plan[0] + s.plan[9] - s.plan[1] - s.plan[10];
        return r < 0 ? 0 : r > 0 ? 2 : 1;
    }
    // Four side signs name the pattern. Four corner signs are its answer.
    template<class G> static void stencil(const G& at, int r, int c, int& axial, int& corner) {
        int m = at(r, c);
        axial = ((sign(at(r, c-1) - m) * 3 + sign(at(r, c+1) - m)) * 3 + sign(at(r-1, c) - m)) * 3 + sign(at(r+1, c) - m);
        corner = ((sign(at(r-1, c-1) - m) * 3 + sign(at(r-1, c+1) - m)) * 3 + sign(at(r+1, c-1) - m)) * 3 + sign(at(r+1, c+1) - m);
    }
    struct Patch { int episode, light, axial, corner; };
    static void patches(const Pict::Page& p, int e, std::vector<Patch>& out) {
        int g[64];
        for (int i = 0; i < 64; ++i) {
            int s = 0;
            for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) s += p.v[(i/8*4+a)*32 + i%8*4+b];
            g[i] = s / 16;
        }
        auto at = [&](int r, int c) { return g[r*8+c]; };
        for (int r = 1; r < 7; ++r) for (int c = 1; c < 7; ++c) {
            Patch q{e, at(r, c), 0, 0};
            stencil(at, r, c, q.axial, q.corner);
            out.push_back(q);
        }
    }
    static void patches(const Shot& s, int e, std::vector<Patch>& out) {
        auto at = [&](int r, int c) { return int(s.v[r*8+c]); };
        for (int r = 1; r < 3; ++r) for (int c = 1; c < 7; ++c) {
            Patch q{e, at(r, c), 0, 0};
            stencil(at, r, c, q.axial, q.corner);
            out.push_back(q);
        }
    }

    static std::vector<std::string> fields() {
        std::vector<std::string> f{"row", "column", "light here", "pattern", "corners", "turn", "net turn", "time", "was here", "was here, change"};
        for (int i = 0; i < 8; ++i) f.push_back("neighbor " + std::to_string(i));
        for (int i = 0; i < 8; ++i) f.push_back("neighbor before " + std::to_string(i));
        for (int i = 0; i < VIEW; ++i) f.push_back("sensor " + std::to_string(i));
        for (int i = 0; i < 8; ++i) f.push_back("sound and color before " + std::to_string(i));
        for (int i = 0; i < PLAN; ++i) f.push_back("planned " + std::to_string(i));
        return f;
    }
    static constexpr int F = 10 + 16 + VIEW + 8 + PLAN;
    struct Ask { Sym x[F + 4]; int pattern, turn, y; unsigned can; };
    // Everything known at this sample. The next one is used only for the answer.
    static Ask ask(const Start& s, int t, int cell) {
        Ask q{};
        const Shot &a = s.shots[t], &b = s.shots[std::max(0, t - 1)];
        int r = 1 + cell / 6, c = 1 + cell % 6, m = a.v[r*8+c], corner, i = 0;
        auto at = [&](int u, int w) { return int(a.v[u*8+w]); };
        stencil(at, r, c, q.pattern, corner);
        q.turn = turn(a);
        auto wide = [](int d) { return Sym(std::max(0, std::min(255, d + 128))); };
        q.x[i++] = Sym(r); q.x[i++] = Sym(c); q.x[i++] = Sym(m);
        q.x[i++] = Sym(q.pattern); q.x[i++] = Sym(corner); q.x[i++] = Sym(q.turn);
        q.x[i++] = wide(a.plan[0] + a.plan[9] - a.plan[1] - a.plan[10]);
        q.x[i++] = Sym(a.at / 4);
        q.x[i++] = b.v[r*8+c]; q.x[i++] = wide(m - b.v[r*8+c]);
        for (auto* v : {&a, &b})
            for (int u = -1; u < 2; ++u) for (int w = -1; w < 2; ++w) if (u || w) q.x[i++] = wide(v->v[(r+u)*8 + c+w] - m);
        for (int k = 0; k < VIEW; ++k) q.x[i++] = a.v[k];
        for (int k = 32; k < VIEW; ++k) q.x[i++] = b.v[k];
        for (int k = 0; k < PLAN; ++k) q.x[i++] = a.plan[k];
        q.can = 2u | (m > STEP ? 1u : 0u) | (m + STEP < 127 ? 4u : 0u);
        q.y = a.whole ? sign(s.shots[t+1].v[r*8+c] - m) : -1;
        return q;
    }

    // Whole starts, in a fixed order: base, correction, selection, check.
    static std::vector<int> pools(const std::vector<Start>& s, uint64_t seed) {
        std::vector<int> pool(s.size(), 3);
        for (int trial = 0; trial < 2; ++trial) {
            std::vector<std::pair<uint64_t,int>> o;
            for (size_t i = 0; i < s.size(); ++i) if (s[i].trial == trial) o.push_back({mix(seed, s[i].id), int(i)});
            std::sort(o.begin(), o.end());
            for (size_t k = 0; k < o.size(); ++k) {
                size_t p = k * 100 / o.size();
                pool[o[k].second] = p < 40 ? 0 : p < 65 ? 1 : p < 80 ? 2 : 3;
            }
        }
        return pool;
    }
    static constexpr const char* LAW = "camera, darker same brighter";
    static Law fit(const std::vector<Start>& s, const std::vector<int>& pool, int upto, uint64_t seed) {
        Sheet q;
        q.F = F;
        for (size_t e = 0; e < s.size(); ++e) if (pool[e] <= upto)
            for (size_t t = 0; t < s[e].shots.size(); ++t) if (s[e].shots[t].whole)
                for (int c = 0; c < 12; ++c) { auto a = ask(s[e], int(t), c); q.add(a.x, a.y, uint32_t(e)); }
        Law l(LAW, 3, fields());
        l.grow(q, seed);
        return l;
    }
    static Law returns(const std::vector<Start>& s, const std::vector<int>& pool, uint64_t seed) {
        Sheet q;
        q.F = F;
        for (size_t e = 0; e < s.size(); ++e) if (!pool[e])
            for (size_t t = 0; t < s[e].shots.size(); ++t) if (s[e].shots[t].due) { auto a = ask(s[e], int(t), 0); q.add(a.x, s[e].shots[t].whole, uint32_t(e)); }
        Law l("camera returns", 2, fields());
        l.grow(q, seed);
        return l;
    }
    enum Source { Photos, Same, Overlap, Own, Factored, Shuffled };
    static constexpr const char* NAMED[6] = {"photos", "same pattern only", "overlapping patterns", "navigation views", "photos, corners apart", "photos, corners shuffled"};
    static void profile(Link& k, Source how, std::vector<Patch> p) {
        std::vector<std::set<int>> who(PATTERNS);
        if (how == Same || how == Overlap) {
            int C = how == Same ? PATTERNS : 70 * 256;
            std::vector<i64> n(size_t(PATTERNS) * C, 0);
            std::vector<int> masks;
            for (int m = 0; m < 256; ++m) if (__builtin_popcount(m) == 4) masks.push_back(m);
            for (int x = 0; x < PATTERNS; ++x) {
                if (how == Same) { n[size_t(x) * C + x] = 1; continue; }
                int code = 0;
                for (int d = 27; d; d /= 3) code = code * 4 + x / d % 3;
                for (int m = 0; m < 70; ++m) n[size_t(x) * C + m * 256 + (code & masks[m])] = 1;
            }
            k.profile(NAMED[how], C, n, std::vector<int32_t>(PATTERNS, PRIOR));
            return;
        }
        if (how == Shuffled) {  // corners change hands among patches of similar light
            std::vector<int> o(p.size());
            for (size_t i = 0; i < o.size(); ++i) o[i] = int(i);
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return p[a].light < p[b].light; });
            Rng g(41);
            for (int b = 0; b < 8; ++b) {
                size_t lo = o.size() * b / 8, hi = o.size() * (b + 1) / 8;
                for (size_t i = hi; i > lo + 1; --i) std::swap(p[o[i-1]].corner, p[o[lo + g.below(int(i - lo))]].corner);
            }
        }
        std::vector<i64> n(PATTERNS * PATTERNS, 0);
        for (auto& q : p) { ++n[q.axial * PATTERNS + q.corner]; who[q.axial].insert(q.episode); }
        if (how == Factored)
            for (int x = 0; x < PATTERNS; ++x) {
                i64 one[4][3] = {};
                for (int c = 0; c < PATTERNS; ++c) for (int d = 0, z = 27; d < 4; ++d, z /= 3) one[d][c / z % 3] += n[x * PATTERNS + c];
                i64 t = one[0][0] + one[0][1] + one[0][2];
                for (int c = 0; c < PATTERNS; ++c) {
                    i128 v = 1;  // product of shares, on a 2^40 scale
                    for (int d = 0, z = 27; d < 4; ++d, z /= 3) v *= t ? (i128(one[d][c / z % 3]) << 20) / t : 0;
                    n[x * PATTERNS + c] = i64(v >> 40);
                }
            }
        std::vector<int32_t> seen;
        for (auto& w : who) seen.push_back(int32_t(w.size()));
        k.profile(NAMED[how], PATTERNS, n, seen);
    }
    // Errors from starts the law never saw, recorded before each answer.
    static Link link(const Law& l, Source how, const std::vector<Patch>& p, const std::vector<Start>& s, const std::vector<int>& pool) {
        Link k;
        profile(k, how, p);
        k.target(l, TURNS);
        std::set<i64> from;
        for (auto& q : p) from.insert(q.episode);
        if (how != Same && how != Overlap) k.sources.assign(from.begin(), from.end());
        for (size_t e = 0; e < s.size(); ++e) if (pool[e] == 1) {
            k.targets.push_back(s[e].id);
            for (size_t t = 0; t < s[e].shots.size(); ++t) if (s[e].shots[t].whole)
                for (int c = 0; c < 12; ++c) {
                    auto a = ask(s[e], int(t), c);
                    int32_t row[3];
                    Link::allow(l.ask(a.x), 3, a.can, row);
                    k.learn(a.turn, a.pattern, row, a.y);
                }
        }
        return k;
    }
    // The one query everything uses: local forecast, then the link if there is one.
    static bool forecast(const Law& l, const Link* k, const Ask& a, int32_t* out) {
        int32_t row[3];
        Link::allow(l.ask(a.x), 3, a.can, row);
        if (k) return k->apply(row, a.turn, a.pattern, a.can, out);
        std::copy(row, row + 3, out);
        return false;
    }
    struct Score { std::vector<double> each; double mean = 0, moved = 0, right = 0; std::array<double,3> turn{}; };
    static Score score(const Law& l, const Link* k, const std::vector<Start>& s, const std::vector<int>& pool, int which) {
        std::vector<int> who;
        for (size_t e = 0; e < s.size(); ++e) if (pool[e] == which) who.push_back(int(e));
        struct Sum { i128 loss = 0; i64 n = 0, moved = 0, right = 0; i128 turn[3] = {}; i64 tn[3] = {}; };
        std::vector<Sum> r(who.size());
        parallel(int(who.size()), [&](int i) {
            auto& z = r[i];
            for (size_t t = 0; t < s[who[i]].shots.size(); ++t) if (s[who[i]].shots[t].whole)
                for (int c = 0; c < 12; ++c) {
                    auto a = ask(s[who[i]], int(t), c);
                    int32_t q[3];
                    z.moved += forecast(l, k, a, q);
                    i128 b = 0;
                    for (int y = 0; y < 3; ++y) { i64 d = (y == a.y ? UNIT : 0) - q[y]; b += i128(d) * d; }
                    z.loss += b; ++z.n;
                    z.turn[a.turn] += b; ++z.tn[a.turn];
                    z.right += std::max_element(q, q + 3) - q == a.y;
                }
        });
        Score o;
        i64 n = 0;
        Sum all;
        const double U = double(UNIT) * UNIT;
        for (auto& z : r) {
            if (!z.n) continue;
            o.each.push_back(double(z.loss) / z.n / U);
            o.mean += o.each.back();
            n += z.n; all.moved += z.moved; all.right += z.right;
            for (int t = 0; t < 3; ++t) { all.turn[t] += z.turn[t]; all.tn[t] += z.tn[t]; }
        }
        o.mean /= o.each.size();
        o.moved = double(all.moved) / n;
        o.right = double(all.right) / n;
        for (int t = 0; t < 3; ++t) o.turn[t] = all.tn[t] ? double(all.turn[t]) / all.tn[t] / U : 0;
        return o;
    }
    // Strength and shrinkage, chosen on the selection starts. Ties borrow less.
    static double choose(Link& k, const Law& l, const std::vector<Start>& s, const std::vector<int>& pool) {
        double best = 1e9;
        int m0 = 0, t0 = PRIOR;
        for (int m : {0, 1, 2, 4, 8, 16}) for (int t : {PRIOR, 0}) {
            k.strength = m;
            k.tau = t;
            k.compile();
            double v = score(l, &k, s, pool, 2).mean;
            if (v < best) { best = v; m0 = m; t0 = t; }
        }
        k.strength = m0;
        k.tau = t0;
        k.compile();
        return best;
    }
};
}  // namespace v1
