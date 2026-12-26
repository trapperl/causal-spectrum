// selfplay ARM GENERATIONS GAMES TREES NOISE KEEP SEED : one learner, its own experience only.
#include "arena.h"
#include <deque>
int exam(const Forest &f, const std::vector<Exam> &ex) {
    int ok = 0;
    #pragma omp parallel for reduction(+:ok)
    for (size_t i = 0; i < ex.size(); i++) { int c = pick(f, ex[i].g), hi = -2; for (int k = 0; k < 7; k++) hi = std::max(hi, int(ex[i].v[k])); ok += ex[i].v[c] == hi; }
    return ok;
}
// Paired games from shared random openings, both seats. Returns points*2 for a.
int match(const Forest &a, const Forest &b, int pairs, u64 seed) {
    int pts = 0;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:pts)
    for (int i = 0; i < pairs * 2; i++) {
        Connect4 g; u64 r = mix(seed << 32 ^ u64(i / 2)); int win = -1;
        while (g.ply < 6) { r = mix(r); int c = int(r % 7); if (g.can(c)) g.play(c); }
        while (g.ply < 42) { bool first = (g.ply & 1) == (i & 1); if (g.play(pick(first ? a : b, g))) { win = first; break; } }
        pts += win < 0 ? 1 : 2 * win;
    }
    return pts;
}
int main(int argc, char **argv) {
    if (argc < 8) return 2;
    Config c; c.merge = Merge(atoi(argv[1])); int gens = atoi(argv[2]); u64 n = strtoull(argv[3], 0, 10); int trees = atoi(argv[4]), noise = atoi(argv[5]); size_t keep = atoi(argv[6]); u64 seed = strtoull(argv[7], 0, 10);
    c.least = env("LEAST", 64); c.gain = env("GAIN", 8); c.asked = env("ASKED", 2); c.width = env("WIDTH", 16384);
    auto ex = exams(4000, 77); std::deque<Data> past; Forest f, first; const char *name[] = {"tree", "marginal", "shuffled", "full"};
    for (int g = 0; g < gens; g++) {
        auto t0 = Clock::now(); past.push_back(games(n, seed * 1000 + g, g ? &f : nullptr, noise)); if (past.size() > keep) past.pop_front(); int tg = ms(t0);
        Data d; for (auto &p : past) { d.x.insert(d.x.end(), p.x.begin(), p.x.end()); d.y.insert(d.y.end(), p.y.begin(), p.y.end()); }
        t0 = Clock::now(); Forest next; u64 states = 0;
        for (int t = 0; t < trees; t++) { c.seed = seed * 1000000 + g * 1000 + t; next.push_back(learn(d, c)); states += next.back().node.size(); }
        f.swap(next); if (!g) first = f; int tl = ms(t0);
        printf("%s gen %d boards %zu states %llu best %d/4000 vs-gen0 %d/2000 play %d ms learn %d ms\n", name[c.merge], g, d.x.size(), (unsigned long long)states, exam(f, ex), g ? match(f, first, 500, 9) : 1000, tg, tl); fflush(stdout);
    }
}
