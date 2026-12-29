// The parts of V1 that must be exact: fractions, evidence sharing over partial
// views, and the owner's swap rule on finite tables.
#pragma once
#include <map>
#include <numeric>
#include "law.h"

namespace v1 {
struct Frac {
    i128 a = 0, b = 1;
    Frac(i128 x = 0, i128 y = 1) : a(x), b(y) {
        if (b < 0) { a = -a; b = -b; }
        i128 p = a < 0 ? -a : a, r = b;
        while (r) { i128 t = p % r; p = r; r = t; }
        if (p > 1) { a /= p; b /= p; }
    }
    static i128 mul(i128 x, i128 y) {
        i128 z;
        if (__builtin_mul_overflow(x, y, &z)) throw std::overflow_error("exact arithmetic limit");
        return z;
    }
    static i128 add(i128 x, i128 y) {
        i128 z;
        if (__builtin_add_overflow(x, y, &z)) throw std::overflow_error("exact arithmetic limit");
        return z;
    }
    Frac operator+(Frac o) const { return {add(mul(a, o.b), mul(o.a, b)), mul(b, o.b)}; }
    Frac operator*(Frac o) const {
        Frac x(a, o.b), y(o.a, b);  // cancel first
        return {mul(x.a, y.a), mul(x.b, y.b)};
    }
    Frac operator/(Frac o) const { return *this * Frac(o.b, o.a); }
    bool operator<(Frac o) const { return mul(a, o.b) < mul(o.a, b); }
    bool operator==(Frac o) const { return a == o.a && b == o.b; }
};
using Row = std::vector<Frac>;

inline Row blend(const std::vector<i64>& n, const Row& parent) {
    i64 N = std::accumulate(n.begin(), n.end(), i64(0));
    Row r;
    for (size_t v = 0; v < n.size(); ++v)
        r.push_back((Frac(n[v]) + Frac(PRIOR) * parent[v]) * Frac(1, N + PRIOR));
    return r;
}
inline Row flat(int K) { return Row(K, Frac(1, K)); }

// Sharing evidence. Hide four of eight bits, gather every donor that still
// fits, and average what followed. All 70 ways to hide four bits count once.
// This is one step of W = Dr^-1 M Dc^-1 M' applied to the donors' outcomes.
struct Bank {
    int K = 2;
    std::map<int, std::vector<i64>> by;  // eight-bit pattern -> outcome counts
    void add(int pattern, int v, i64 times) {
        auto& r = by[pattern];
        r.resize(K);
        r[v] += times;
    }
};
inline Row share(const Bank& bank, int pattern, const Row& base, int& empty) {
    Row sum(bank.K);
    empty = 0;
    for (int m = 0; m < 256; ++m) {
        if (__builtin_popcount(m) != 4) continue;
        std::vector<i64> hit(bank.K);
        i64 N = 0;
        for (auto& [p, row] : bank.by)
            if (!((p ^ pattern) & m))
                for (int v = 0; v < bank.K; ++v) { hit[v] += row[v]; N += row[v]; }
        if (!N) ++empty;
        for (int v = 0; v < bank.K; ++v) sum[v] = sum[v] + (N ? Frac(hit[v], N) : base[v]);
    }
    for (auto& x : sum) x = x * Frac(1, 70);
    return sum;
}

// The swap rule. Two states are the same only if every action gives the same
// joint outcomes AND leads to the same kinds of state, checked by whole-number
// cross-multiplication. A missing row is never evidence of sameness.
struct Edge { std::vector<int> seen; int next; i64 count; };
using Menu = std::vector<std::vector<Edge>>;  // per action
enum Verdict { SAME, DIFFERENT, UNKNOWN };
struct Roles {
    std::vector<int> role, residual;
    std::vector<std::vector<int>> members;
    std::vector<Verdict> pairs;  // i<j in order
};
inline Roles swap_rule(const std::vector<Menu>& s, int horizon) {
    using Key = std::pair<std::vector<int>, int>;
    int n = int(s.size());
    std::vector<int> role(n, 0);
    std::vector<Verdict> v(size_t(n) * n, SAME);
    auto tally = [&](const std::vector<Edge>& e, i128& N) {
        std::map<Key, i128> m;
        N = 0;
        for (auto& x : e) if (x.count) { m[{x.seen, role.at(x.next)}] += x.count; N += x.count; }
        return m;
    };
    for (int h = 0; h < horizon; ++h) {
        std::vector<std::vector<std::pair<std::map<Key, i128>, i128>>> t(n);
        for (int i = 0; i < n; ++i)
            for (auto& e : s[i]) { i128 N; auto m = tally(e, N); t[i].push_back({m, N}); }
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) {
                if (t[i].size() != t[j].size()) throw std::invalid_argument("action menus differ");
                Verdict r = SAME;
                for (size_t a = 0; a < t[i].size() && r != DIFFERENT; ++a) {
                    auto& [p, N] = t[i][a];
                    auto& [q, M] = t[j][a];
                    if (!N || !M) { r = UNKNOWN; continue; }
                    bool equal = p.size() == q.size();
                    for (auto x = p.begin(), y = q.begin(); equal && x != p.end(); ++x, ++y)
                        equal = x->first == y->first &&
                                Frac::mul(x->second, M) == Frac::mul(y->second, N);
                    if (!equal) r = DIFFERENT;
                }
                v[size_t(i) * n + j] = r;
            }
        std::vector<int> next(n);
        for (int j = 0; j < n; ++j) {
            next[j] = j;
            for (int i = 0; i < j; ++i)
                if (v[size_t(i) * n + j] == SAME) { next[j] = next[i]; break; }
        }
        role = next;
    }
    Roles out;
    out.role = role;
    std::map<int, int> at;
    for (int i = 0; i < n; ++i) {
        auto [it, fresh] = at.insert({role[i], int(out.members.size())});
        if (fresh) out.members.emplace_back();
        out.residual.push_back(int(out.members[it->second].size()));
        out.members[it->second].push_back(i);
        for (int j = i + 1; j < n; ++j) out.pairs.push_back(v[size_t(i) * n + j]);
    }
    return out;
}
}  // namespace v1
