#pragma once
#include <array>
#include <chrono>
#include <cstdlib>
#include <string>
#include "connect4.h"
using Clock = std::chrono::steady_clock;
static int ms(Clock::time_point t) { return int(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t).count()); }
inline int env(const char *k, int d) { const char *s = getenv(k); return s ? atoi(s) : d; }
using Forest = std::vector<Machine>;
int guess(const Forest &f, const Board &b) { int s = 0; for (auto &m : f) s += m.predict(b); return s / int(f.size()); }
int pick(const Forest &f, const Connect4 &g) {
    int best = -1, top = -1;
    for (int c = 0; c < 7; c++) if (g.can(c)) {
        Connect4 n = g; n.play(c); int v = guess(f, n.seen());
        if (v > top) top = v, best = c;
    }
    return best;
}
// Games: random opening, then the given player with some random moves. Labels are final results only.
Data games(u64 count, u64 seed, const Forest *f, int noise) {
    std::vector<Data> part(omp_get_max_threads());
    const int opening = env("OPENING", 12);
    const u64 block = 1024, blocks = (count + block - 1) / block;
    std::vector<Data> out(blocks);
    #pragma omp parallel for schedule(dynamic, 1)
    for (u64 b = 0; b < blocks; b++) for (u64 i = b * block; i < std::min(count, (b + 1) * block); i++) {
        u64 r = mix(seed << 32 ^ i); Connect4 g; Board seen[42]; int win = -1, open = int(mix(r) % (opening + 1));
        while (g.ply < 42) {
            int mv[7], n = 0; for (int c = 0; c < 7; c++) if (g.can(c)) mv[n++] = c;
            r = mix(r); int c = mv[(r >> 8) % n];
            if (f && g.ply >= open && int(r % 100) >= noise) c = pick(*f, g);
            bool w = g.play(c); seen[g.ply - 1] = g.seen();
            if (w) { win = (g.ply - 1) & 1; break; }
        }
        for (int p = 0; p < g.ply; p++) { out[b].x.push_back(seen[p]); out[b].y.push_back(win < 0 ? 1 : (p & 1) == win ? 2 : 0); }
    }
    Data d; u64 n = 0; for (auto &o : out) n += o.x.size();
    d.x.reserve(n); d.y.reserve(n);
    for (auto &o : out) { d.x.insert(d.x.end(), o.x.begin(), o.x.end()); d.y.insert(d.y.end(), o.y.begin(), o.y.end()); Data().x.swap(o.x); }
    return d;
}
struct Exam { Connect4 g; int8_t v[7]; };
std::vector<Exam> exams(int want, u64 seed) { // solved positions where the choice matters and no move wins at once
    std::vector<Exam> all(want);
    #pragma omp parallel
    { Solver4 s(20);
      #pragma omp for schedule(dynamic, 8)
      for (int i = 0; i < want; i++) for (u64 k = 0;; k++) {
        u64 r = mix(seed << 40 ^ u64(i) << 16 ^ k); Connect4 g; int target = 16 + int(r % 13); bool bad = false;
        while (g.ply < target && !bad) { r = mix(r); int c = int(r % 7); if (!g.can(c)) continue; if (g.play(c)) bad = true; }
        if (bad) continue;
        Exam e; e.g = g; int lo = 2, hi = -2; bool now = false;
        for (int c = 0; c < 7; c++) { e.v[c] = -9; if (!g.can(c)) continue; if (g.wins(c)) { now = true; break; } Connect4 n = g; n.play(c); int v = -s.solve(n); e.v[c] = int8_t(v); lo = std::min(lo, v); hi = std::max(hi, v); }
        if (now || lo == hi) continue;
        all[i] = e; break;
      } }
    return all;
}
