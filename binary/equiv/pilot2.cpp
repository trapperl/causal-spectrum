// pilot2 GAMES TREES ARM : same games for every arm. ARM is merge(0/3) order look.
#define ROUND2
#include "arena.h"
int main(int argc, char **argv) {
    const u64 n = strtoull(argv[1], 0, 10); const int trees = atoi(argv[2]); omp_set_num_threads(2);
    // Teacher: one generation of self-play, so games are better than random.
    setenv("OPENING", "36", 1); Data base = games(60000, 21, nullptr, 0); Config t; Forest teacher{learn(base, t)};
    const Data d = games(n, 22, &teacher, 10), v = games(10000, 23, &teacher, 10); const auto ex = exams(3000, 77);
    for (int a = 3; a + 2 < argc; a += 3) {
        Config c; c.merge = Merge(atoi(argv[a])); c.order = atoi(argv[a + 1]); c.look = atoi(argv[a + 2]); if (getenv("GAIN2")) c.gain2 = env("GAIN2", 24);
        Forest f; auto t0 = Clock::now(); u64 states = 0, err = 0; for (int k = 0; k < trees; k++) { c.seed = 50 + k; f.push_back(learn(d, c)); states += f.back().node.size(); }
        const int time = ms(t0);
        for (size_t i = 0; i < v.x.size(); i++) { i64 e = guess(f, v.x[i]) - (v.y[i] == 2 ? 65535 : v.y[i] == 1 ? 32768 : 0); err += u64(e * e) >> 16; }
        int ok = 0; for (auto &e : ex) { int k = pick(f, e.g), hi = -2; for (int j = 0; j < 7; j++) hi = std::max(hi, int(e.v[j])); ok += e.v[k] == hi; }
        printf("%s order %d look %d  boards %zu  states %llu  error %llu  best %d/3000  %d ms\n", c.merge ? "full" : "tree", c.order, c.look, d.x.size(), (unsigned long long)states, (unsigned long long)(err / v.x.size()), ok, time); fflush(stdout);
    }
}
