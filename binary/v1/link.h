// A link lets one kind of experience correct forecasts about another.
//
// The source says which situations behave alike: its profile for situation x is
// how often each source answer goes with x. The target says what was wrong with
// its own forecasts, and by how much. One centered pass of the shared-context
// walk spreads those errors to situations with similar profiles. The source
// never says which way to correct, only who shares a correction with whom.
//
// Nothing borrowed is ever added to a count. Switching the link off returns the
// local forecast, bit for bit.
#pragma once
#include <climits>
#include "law.h"

namespace v1 {
struct Link {
    static constexpr i64 H = 1 << 16;
    std::string law, source;             // whose forecasts, whose experience
    int X = 0, C = 0, Y = 0, S = 0;      // situations, source answers, answers, strata
    int tau = PRIOR, strength = 0;       // shrinkage, sixteenths of the correction
    bool on = true, stale = false;
    uint64_t version = 0;                // the local law the errors were measured against
    std::vector<int32_t> weight;         // X x C, sixteenth-bit profile
    std::vector<int32_t> support;        // distinct source episodes per situation
    std::vector<i64> count;              // X x C, source evidence
    std::vector<i64> n, error;           // S x X, and S x X x Y, target evidence
    std::vector<i64> sources, targets;   // episode IDs behind each side
    std::vector<i64> fix;                // derived: S x X x Y, forecast units

    static uint64_t stamp(const Law& l) {
        uint64_t h = mix(l.K, l.nodes.size());
        for (auto q : l.q) h = mix(h, uint64_t(q));
        for (auto& t : l.nodes) h = mix(h, uint64_t(t.test.kind) << 48 ^ uint64_t(t.test.a) << 32 ^ uint64_t(t.test.b) << 16 ^ uint64_t(t.test.t));
        return h;
    }
    void check(const Law& l) { stale = version != stamp(l); }

    static i128 times(i128 a, i128 b) { i128 r; if (__builtin_mul_overflow(a, b, &r)) throw std::overflow_error("link"); return r; }
    static i128 plus(i128 a, i128 b) { i128 r; if (__builtin_add_overflow(a, b, &r)) throw std::overflow_error("link"); return r; }
    static i128 near(i128 a, i128 d) { return a >= 0 ? (a + d / 2) / d : -((-a + d / 2) / d); }

    // Rows of counts become weights. Leftover units stay unassigned.
    void profile(std::string who, int columns, std::vector<i64> counts, std::vector<int32_t> seen) {
        source = std::move(who);
        C = columns;
        X = int(seen.size());
        support = std::move(seen);
        count = std::move(counts);
        weight.assign(count.size(), 0);
        for (int x = 0; x < X; ++x) {
            i64 t = 0;
            for (int c = 0; c < C; ++c) t += count[size_t(x) * C + c];
            if (t) for (int c = 0; c < C; ++c) weight[size_t(x) * C + c] = int32_t(times(H, count[size_t(x) * C + c]) / t);
        }
    }
    void target(const Law& l, int strata) {
        law = l.name;
        Y = l.K;
        S = strata;
        version = stamp(l);
        stale = false;
        n.assign(size_t(S) * X, 0);
        error.assign(size_t(S) * X * Y, 0);
    }
    bool usable(int x) const { return x >= 0 && x < X && support[x] >= PRIOR; }
    // One forecast the local law made before seeing the answer.
    void learn(int s, int x, const int32_t* row, int y) {
        if (!usable(x)) return;
        size_t at = size_t(s) * X + x;
        ++n[at];
        for (int v = 0; v < Y; ++v) error[at * Y + v] += (v == y ? UNIT : 0) - row[v];
    }
    void compile() {
        fix.assign(size_t(S) * X * Y, 0);
        for (int s = 0; s < S; ++s) {
            i64 N = 0;
            for (int x = 0; x < X; ++x) N += n[size_t(s) * X + x];
            if (!N) continue;
            std::vector<i128> mass(C, 0);
            for (int c = 0; c < C; ++c) for (int x = 0; x < X; ++x) mass[c] = plus(mass[c], times(weight[size_t(x) * C + c], n[size_t(s) * X + x]));
            for (int v = 0; v < Y; ++v) {
                i128 all = 0;
                for (int x = 0; x < X; ++x) all = plus(all, error[(size_t(s) * X + x) * Y + v]);
                std::vector<i128> h(C, 0);
                for (int c = 0; c < C; ++c) {
                    i128 den = times(N, mass[c] + H * tau), num = 0;
                    if (!mass[c]) continue;
                    for (int x = 0; x < X; ++x) num = plus(num, times(weight[size_t(x) * C + c], error[(size_t(s) * X + x) * Y + v]));
                    h[c] = near(plus(times(N, num), -times(mass[c], all)), den);
                }
                for (int x = 0; x < X; ++x) {
                    if (!usable(x)) continue;
                    i128 d = 0;
                    bool overlap = false;
                    for (int c = 0; c < C; ++c) {
                        i128 w = weight[size_t(x) * C + c];
                        overlap = overlap || (w && mass[c]);
                        d = plus(d, times(plus(times(N, w), -mass[c]), h[c]));
                    }
                    d = near(d, times(N, H));
                    if (d > LLONG_MAX / 32 || d < LLONG_MIN / 32) throw std::overflow_error("link");
                    if (overlap) fix[(size_t(s) * X + x) * Y + v] = i64(d);
                }
            }
        }
    }
    // Largest remainders back to one whole forecast, over the answers allowed.
    static void whole(const i64* v, int Y, int32_t* out) {
        i64 t = 0, used = 0;
        for (int y = 0; y < Y; ++y) t += v[y];
        std::vector<std::pair<i64,int>> rest;
        for (int y = 0; y < Y; ++y) {
            i128 q = i128(v[y]) * UNIT;
            out[y] = int32_t(q / t);
            used += out[y];
            rest.push_back({-i64(q % t), y});
        }
        std::sort(rest.begin(), rest.end());
        for (i64 i = 0; i < UNIT - used; ++i) ++out[rest[i].second];
    }
    // Rule out answers that cannot happen. can is a bit per answer.
    static void allow(const int32_t* row, int Y, unsigned can, int32_t* out) {
        std::vector<i64> v(Y);
        i64 t = 0;
        for (int y = 0; y < Y; ++y) t += v[y] = can >> y & 1 ? row[y] : 0;
        if (!t) throw std::logic_error("no possible answer");
        if (t == UNIT) std::copy(row, row + Y, out);
        else whole(v.data(), Y, out);
    }
    // The live forecast. local must already be limited to the answers allowed.
    bool apply(const int32_t* local, int s, int x, unsigned can, int32_t* out) const {
        std::copy(local, local + Y, out);
        if (!on || stale || !strength || !usable(x) || fix.empty()) return false;
        const i64* d = &fix[(size_t(s) * X + x) * Y];
        std::vector<i64> v(Y);
        i64 t = 0;
        bool any = false;
        for (int y = 0; y < Y; ++y) {
            any = any || d[y];
            t += v[y] = can >> y & 1 ? std::max<i64>(0, 16 * i64(local[y]) + strength * d[y]) : 0;
        }
        if (!any || !t) return false;
        whole(v.data(), Y, out);
        return !std::equal(out, out + Y, local);
    }
    void save(Out& o) const {
        o.str("link 1"); o.str(law); o.str(source);
        for (int v : {X, C, Y, S, tau, strength, int(on)}) o.raw(v);
        o.raw(version);
        o.vec(weight); o.vec(support); o.vec(count); o.vec(n); o.vec(error); o.vec(sources); o.vec(targets);
    }
    void load(In& i) {
        std::string s;
        int live;
        i.str(s);
        if (s != "link 1") throw std::runtime_error("unknown link version");
        i.str(law); i.str(source);
        for (int* v : {&X, &C, &Y, &S, &tau, &strength, &live}) i.raw(*v);
        on = live;
        i.raw(version);
        i.vec(weight); i.vec(support); i.vec(count); i.vec(n); i.vec(error); i.vec(sources); i.vec(targets);
        if (weight.size() != size_t(X) * C || support.size() != size_t(X) || n.size() != size_t(S) * X || error.size() != n.size() * Y)
            throw std::runtime_error("damaged link");
        compile();
    }
};
}  // namespace v1
