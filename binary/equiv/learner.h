// Contextual equivalence machine. Integers only: no gradients, no floating point.
//
// A state is a set of boards that have answered the same questions. A question
// reads one raw square (0 empty, 1 mine, 2 theirs). Two states are merged when,
// for every (square, answer) context both have seen, their outcome counts are
// indistinguishable. With merging off this is an ordinary decision tree.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <immintrin.h>
#include <omp.h>
using u8 = uint8_t; using u32 = uint32_t; using u64 = uint64_t; using i64 = int64_t;
using u128 = unsigned __int128;
struct Board { u64 me, op; };
inline int cell(const Board &b, int f) { return int(b.me >> f & 1) | int(b.op >> f & 1) << 1; }
inline u64 mix(u64 x) { x += 0x9e3779b97f4a7c15ull; x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9ull; x = (x ^ x >> 27) * 0x94d049bb133111ebull; return x ^ x >> 31; }

enum Merge { TREE, MARGINAL, SHUFFLED, FULL };
struct Config {
    int cells = 42;
    Merge merge = FULL;
    int width = 16384;     // states that may ask another question, per level
    int depth = 40;
    u32 least = 64;        // examples needed to ask a question
    u32 gain = 8;          // squared-error reduction needed, in examples
    u32 chi = 12;          // per-context disagreement allowed by chance
    u32 slack = 400;       // tolerated real disagreement: 1/slack per effective example
    u32 support = 8;       // examples each side needs for a context to count
    int bin = 256;         // states with similar outcomes compared together
    int asked = 2;         // each state considers 1/asked of the squares
    u64 seed = 1;
};
struct Node { int next[3] = {-1, -1, -1}; int value = 32768; int cell = -1; };
struct Machine {
    std::vector<Node> node;
    int predict(const Board &b) const {
        int i = 0;
        for (;;) {
            const Node &q = node[i];
            if (q.cell < 0) return q.value;
            int j = q.next[cell(b, q.cell)];
            if (j < 0) return q.value;
            i = j;
        }
    }
};
struct Data { std::vector<Board> x; std::vector<u8> y; }; // y: 0 loss, 1 draw, 2 win
struct Hist { u32 c[64][3][3]; };                          // square, answer, outcome

inline void tally(const Board *x, u64 n, int y, Hist &h, int cells) {
    const __m512i one = _mm512_set1_epi8(1);
    alignas(64) u8 a[64], b[64];
    for (u64 i = 0; i < n;) {
        u64 e = std::min(n, i + 255);
        __m512i p = _mm512_setzero_si512(), q = p;
        u32 m = u32(e - i);
        for (; i < e; i++) {
            p = _mm512_mask_add_epi8(p, x[i].me, p, one);
            q = _mm512_mask_add_epi8(q, x[i].op, q, one);
        }
        _mm512_store_si512(a, p); _mm512_store_si512(b, q);
        for (int f = 0; f < cells; f++) {
            h.c[f][1][y] += a[f]; h.c[f][2][y] += b[f]; h.c[f][0][y] += m - a[f] - b[f];
        }
    }
}
struct Seg { u64 at, n; int y; };
struct State {
    std::vector<Seg> seg;
    u64 n[3] = {0, 0, 0};
    int node = -1, prior = 32768, ask = -1;
    u64 gain = 0;
    u64 total() const { return n[0] + n[1] + n[2]; }
};
inline int score(const u64 n[3], int prior, u64 k = 8) {
    u64 t = n[0] + n[1] + n[2];
    return int((n[2] * 65535 + n[1] * 32768 + u64(prior) * k) / (t + k));
}
// Disagreement of two outcome rows in 1/256 units of chi-square, and whether
// it exceeds what chance plus the tolerated difference explain.
inline bool differ(const u32 *a, const u32 *b, u64 A, u64 B, const Config &c, u64 &stat) {
    u128 sum = 0;
    for (int y = 0; y < 3; y++) {
        u64 s = u64(a[y]) + b[y];
        if (!s) continue;
        i64 d = i64(a[y] * B) - i64(b[y] * A);
        u64 m = d < 0 ? -d : d;
        sum += u128(m) * m / s;
    }
    stat = u64(sum * 256 / (u128(A) * B));
    u64 effective = u64(u128(A) * B / (A + B));
    return stat > 256ull * c.chi + 256 * effective / c.slack;
}
// Full test over contexts. Returns false if any context tells them apart.
inline bool same(const Hist &a, const u64 na[3], const Hist &b, const u64 nb[3], const Config &c, u64 &dist) {
    u32 p[3], q[3];
    for (int y = 0; y < 3; y++) p[y] = u32(na[y]), q[y] = u32(nb[y]);
    u64 A = na[0] + na[1] + na[2], B = nb[0] + nb[1] + nb[2], s = 0;
    if (differ(p, q, A, B, c, s)) return false;
    if (c.merge == MARGINAL) { dist = s; return true; }
    u64 sum = s, count = 1;
    for (int f = 0; f < c.cells; f++) for (int v = 0; v < 3; v++) {
        const u32 *x = a.c[f][v], *y = b.c[f][v];
        u64 X = u64(x[0]) + x[1] + x[2], Y = u64(y[0]) + y[1] + y[2];
        if (X < c.support || Y < c.support) continue;
        if (differ(x, y, X, Y, c, s)) return false;
        sum += s; count++;
    }
    dist = sum / count;
    return true;
}
inline void question(State &s, const Hist &h, const Config &c, u64 key) {
    u64 n = s.total();
    s.ask = -1; s.gain = 0;
    if (n < c.least || s.n[0] == n || s.n[1] == n || s.n[2] == n) return;
    u128 base = 0;
    for (u64 k : s.n) base += u128(k) * k * 256;
    u64 before = u64(base / n), best = before + 256ull * c.gain;
    for (int f = 0; f < c.cells; f++) {
        if (c.asked > 1 && mix(key * 64 + f) % c.asked) continue;
        u64 after = 0;
        for (int v = 0; v < 3; v++) {
            u64 t = 0; u128 q = 0;
            for (int y = 0; y < 3; y++) { u64 k = h.c[f][v][y]; t += k; q += u128(k) * k * 256; }
            if (t) after += u64(q / t);
        }
        if (after > best) best = after, s.ask = f, s.gain = after - before;
    }
}
struct Report { int level; u64 examples, children, states, asking; };

inline Machine learn(const Data &d, const Config &c, std::vector<Report> *log = nullptr) {
    const u64 N = d.x.size();
    std::vector<Board> cur(N), nxt(N);
    Machine mach;
    State root;
    u64 at[4] = {0, 0, 0, 0};
    for (u64 i = 0; i < N; i++) root.n[d.y[i]]++;
    at[1] = root.n[0]; at[2] = at[1] + root.n[1];
    for (int y = 0; y < 3; y++) if (root.n[y]) root.seg.push_back({at[y], root.n[y], y});
    for (u64 i = 0; i < N; i++) cur[at[d.y[i]]++] = d.x[i];
    std::vector<State> states;
    {
        std::vector<Hist> h(1); memset(&h[0], 0, sizeof(Hist));
        for (auto &s : root.seg) tally(&cur[s.at], s.n, s.y, h[0], c.cells);
        root.node = 0; mach.node.push_back({}); mach.node[0].value = score(root.n, 32768);
        question(root, h[0], c, mix(c.seed));
        if (root.ask >= 0) states.push_back(root);
    }
    for (int level = 1; level <= c.depth && !states.empty(); level++) {
        // Route every example to its next state, keeping outcomes apart.
        struct Task { u64 at, n; int s, y; u64 count[3], to[3]; };
        std::vector<Task> task;
        for (int s = 0; s < int(states.size()); s++) for (auto &g : states[s].seg)
            for (u64 o = 0; o < g.n; o += 1 << 18) task.push_back({g.at + o, std::min<u64>(1 << 18, g.n - o), s, g.y, {0, 0, 0}, {0, 0, 0}});
        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t t = 0; t < task.size(); t++) {
            auto &k = task[t]; int f = states[k.s].ask; u64 a = 0, b = 0;
            for (u64 i = k.at; i < k.at + k.n; i++) a += cur[i].me >> f & 1, b += cur[i].op >> f & 1;
            k.count[0] = k.n - a - b; k.count[1] = a; k.count[2] = b;
        }
        std::vector<State> child(states.size() * 3);
        std::vector<u64> bucket(states.size() * 9, 0);
        for (auto &k : task) for (int v = 0; v < 3; v++) bucket[k.s * 9 + v * 3 + k.y] += k.count[v];
        u64 used = 0;
        for (size_t b = 0; b < bucket.size(); b++) {
            u64 n = bucket[b]; bucket[b] = used;
            if (n) { child[b / 3].seg.push_back({used, n, int(b % 3)}); child[b / 3].n[b % 3] = n; }
            used += n;
        }
        for (auto &k : task) for (int v = 0; v < 3; v++) { u64 &p = bucket[k.s * 9 + v * 3 + k.y]; k.to[v] = p; p += k.count[v]; }
        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t t = 0; t < task.size(); t++) {
            auto k = task[t]; int f = states[k.s].ask;
            for (u64 i = k.at; i < k.at + k.n; i++) nxt[k.to[cell(cur[i], f)]++] = cur[i];
        }
        std::swap(cur, nxt);
        std::vector<int> live;
        for (int i = 0; i < int(child.size()); i++) if (child[i].total()) {
            child[i].prior = mach.node[states[i / 3].node].value;
            live.push_back(i);
        }
        std::vector<Hist> h(live.size());
        #pragma omp parallel for schedule(dynamic, 4)
        for (size_t i = 0; i < live.size(); i++) {
            memset(&h[i], 0, sizeof(Hist));
            for (auto &g : child[live[i]].seg) tally(&cur[g.at], g.n, g.y, h[i], c.cells);
        }
        // Compare states with similar outcomes, largest first within each bin.
        std::vector<int> group(live.size());
        if (c.merge == TREE) for (size_t i = 0; i < live.size(); i++) group[i] = int(i);
        else {
            std::vector<int> order(live.size()), rate(live.size());
            for (size_t i = 0; i < live.size(); i++) order[i] = int(i), rate[i] = score(child[live[i]].n, child[live[i]].prior);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return rate[a] != rate[b] ? rate[a] < rate[b] : a < b; });
            const int bins = int((order.size() + c.bin - 1) / c.bin);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int b = 0; b < bins; b++) {
                std::vector<int> m(order.begin() + size_t(b) * c.bin, order.begin() + std::min(order.size(), size_t(b + 1) * c.bin));
                std::sort(m.begin(), m.end(), [&](int x, int y) { u64 p = child[live[x]].total(), q = child[live[y]].total(); return p != q ? p > q : x < y; });
                std::vector<int> lead; std::vector<Hist> sum; std::vector<std::array<u64, 3>> cnt; std::vector<int> member;
                for (int i : m) {
                    int best = -1; u64 near = ~0ull;
                    for (size_t g = 0; g < lead.size(); g++) {
                        u64 dist;
                        if (same(sum[g], cnt[g].data(), h[i], child[live[i]].n, c, dist) && dist < near) near = dist, best = int(g);
                    }
                    if (best < 0) {
                        best = int(lead.size()); lead.push_back(i); sum.push_back(h[i]);
                        cnt.push_back({child[live[i]].n[0], child[live[i]].n[1], child[live[i]].n[2]});
                    } else {
                        const u32 *p = &h[i].c[0][0][0]; u32 *q = &sum[best].c[0][0][0];
                        for (int j = 0; j < c.cells * 9; j++) q[j] += p[j];
                        for (int y = 0; y < 3; y++) cnt[best][y] += child[live[i]].n[y];
                    }
                    member.push_back(best);
                }
                if (c.merge == SHUFFLED) // same group sizes, membership scrambled inside the bin
                    for (size_t i = member.size(); i > 1; i--) std::swap(member[i - 1], member[mix(c.seed ^ u64(level) << 40 ^ u64(b) << 20 ^ i) % i]);
                std::vector<int> first(lead.size(), -1);
                for (size_t i = 0; i < m.size(); i++) { int &l = first[member[i]]; if (l < 0) l = m[i]; group[m[i]] = l; }
            }
        }
        // Pool the evidence of merged states. The first (largest) one leads.
        std::vector<State> made; std::vector<int> where(live.size(), -1); std::vector<int> leader;
        for (size_t i = 0; i < live.size(); i++) if (group[i] == int(i)) {
            where[i] = int(made.size()); leader.push_back(int(i)); made.push_back(std::move(child[live[i]]));
            made.back().node = int(mach.node.size()); mach.node.push_back({});
        }
        for (size_t i = 0; i < live.size(); i++) {
            int g = where[group[i]];
            mach.node[states[live[i] / 3].node].next[live[i] % 3] = made[g].node;
            if (group[i] == int(i)) continue;
            auto &s = child[live[i]]; auto &t = made[g]; auto &a = h[group[i]];
            t.seg.insert(t.seg.end(), s.seg.begin(), s.seg.end());
            for (int y = 0; y < 3; y++) t.n[y] += s.n[y];
            const u32 *p = &h[i].c[0][0][0]; u32 *q = &a.c[0][0][0];
            for (int j = 0; j < 64 * 9; j++) q[j] += p[j];
        }
        #pragma omp parallel for schedule(dynamic, 16)
        for (size_t g = 0; g < made.size(); g++) {
            mach.node[made[g].node].value = score(made[g].n, made[g].prior);
            if (level < c.depth) question(made[g], h[leader[g]], c, mix(c.seed ^ u64(made[g].node) << 20));
        }
        std::vector<int> go;
        for (size_t g = 0; g < made.size(); g++) if (made[g].ask >= 0) go.push_back(int(g));
        if (int(go.size()) > c.width) {
            std::sort(go.begin(), go.end(), [&](int a, int b) { return made[a].gain != made[b].gain ? made[a].gain > made[b].gain : a < b; });
            go.resize(c.width); std::sort(go.begin(), go.end());
        }
        for (auto &s : states) mach.node[s.node].cell = s.ask;
        if (log) log->push_back({level, used, live.size(), made.size(), go.size()});
        std::vector<State> keep; keep.reserve(go.size());
        for (int g : go) keep.push_back(std::move(made[g]));
        states.swap(keep);
    }
    return mach;
}
