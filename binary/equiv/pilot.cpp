#include "arena.h"
int main(int argc, char **argv) {
    std::string mode = argc > 1 ? argv[1] : "test";
    if (mode == "test") {
        // Solver against plain minimax on late positions; tallies against direct counting.
        struct Slow { static int go(const Connect4 &g) { if (g.ply == 42) return 0; int b = -1; for (int c = 0; c < 7; c++) if (g.can(c)) { Connect4 n = g; if (n.play(c)) return 1; b = std::max(b, -go(n)); } return b; } };
        int checked = 0; Solver4 s(18);
        for (u64 i = 0; checked < 400; i++) { u64 r = mix(i); Connect4 g; bool bad = false; while (g.ply < 31 && !bad) { r = mix(r); int c = int(r % 7); if (g.can(c)) bad = g.play(c); } if (bad) continue; if (s.solve(g) != Slow::go(g)) { puts("SOLVER MISMATCH"); return 1; } checked++; }
        Data d = games(2000, 5, nullptr, 0); Hist a, b; memset(&a, 0, sizeof a); memset(&b, 0, sizeof b);
        for (size_t i = 0; i < d.x.size(); i++) { if (d.x[i].me & d.x[i].op) { puts("OVERLAP"); return 1; } for (int f = 0; f < 42; f++) b.c[f][cell(d.x[i], f)][d.y[i]]++; }
        for (int y = 0; y < 3; y++) { std::vector<Board> z; for (size_t i = 0; i < d.x.size(); i++) if (d.y[i] == y) z.push_back(d.x[i]); tally(z.data(), z.size(), y, a, 42); }
        if (memcmp(&a, &b, sizeof a)) { puts("TALLY MISMATCH"); return 1; }
        // Same machine regardless of thread count.
        Config c; Machine m = learn(d, c); int t = omp_get_max_threads(); omp_set_num_threads(1); Machine k = learn(d, c); omp_set_num_threads(t);
        if (m.node.size() != k.node.size() || memcmp(m.node.data(), k.node.data(), m.node.size() * sizeof(Node))) { puts("NOT DETERMINISTIC"); return 1; }
        printf("tests passed: solver 400, tally %zu boards, determinism %zu states\n", d.x.size(), m.node.size());
        return 0;
    }
    // pilot GAMES TREES [slack chi width]
    u64 n = strtoull(argv[2], 0, 10); int trees = atoi(argv[3]);
    Config base; if (argc > 4) base.slack = atoi(argv[4]); if (argc > 5) base.chi = atoi(argv[5]); if (argc > 6) base.width = atoi(argv[6]);
    auto t0 = Clock::now(); Data d = games(n, 11, nullptr, 0), v = games(20000, 12, nullptr, 0); int tg = ms(t0);
    t0 = Clock::now(); auto ex = exams(2000, 77); printf("positions %zu, generated in %d ms, exams in %d ms\n", d.x.size(), tg, ms(t0));
    int chance = 0; for (auto &e : ex) { int hi = -2, k = 0, g = 0; for (int c = 0; c < 7; c++) if (e.v[c] > -9) hi = std::max(hi, int(e.v[c])), k++; for (int c = 0; c < 7; c++) g += e.v[c] == hi; chance += 1000 * g / k; }
    printf("random mover picks a best move %d.%d%%\n", chance / int(ex.size()) / 10, chance / int(ex.size()) % 10);
    const char *name[] = {"tree", "marginal", "shuffled", "full"};
    for (int a : {0, 1, 2, 3}) {
        Config c = base; c.merge = Merge(a); Forest f; std::vector<Report> log; t0 = Clock::now(); u64 states = 0;
        for (int t = 0; t < trees; t++) { c.seed = 100 + t; f.push_back(learn(d, c, t ? nullptr : &log)); states += f.back().node.size(); }
        int tt = ms(t0); u64 err = 0; int ok = 0;
        #pragma omp parallel for reduction(+:err)
        for (size_t i = 0; i < v.x.size(); i++) { i64 e = guess(f, v.x[i]) - (v.y[i] == 2 ? 65535 : v.y[i] == 1 ? 32768 : 0); err += u64(e * e) >> 16; }
        #pragma omp parallel for reduction(+:ok)
        for (size_t i = 0; i < ex.size(); i++) { int c = pick(f, ex[i].g), hi = -2; for (int k = 0; k < 7; k++) hi = std::max(hi, int(ex[i].v[k])); ok += ex[i].v[c] == hi; }
        u64 kids = 0, made = 0; for (auto &r : log) kids += r.children, made += r.states;
        printf("%-9s error %llu/65536  best moves %d/2000  states %llu  merged %llu%%  levels %zu  %d ms\n", name[a], (unsigned long long)(err / v.x.size()), ok, (unsigned long long)states, (unsigned long long)(100 - 100 * made / std::max<u64>(1, kids)), log.size(), tt);
        fflush(stdout);
    }
}
