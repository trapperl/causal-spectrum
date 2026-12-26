// A world built from R102's warning: the difference that matters is invisible
// in every small view and returns later. Prediction: order k solves parity p iff k >= p-1.
#include "learner2.h"
Data world(u64 n, int cells, int p, u64 seed) {
    Data d;
    for (u64 i = 0; i < n; i++) {
        u64 r = mix(seed << 40 ^ i), bits = r & ((1ull << cells) - 1); int k = 0;
        for (int j = 0; j < p; j++) k ^= int(bits >> (j * (cells - 1) / std::max(1, p - 1)) & 1);
        if ((r >> 40) % 10 == 0) k ^= 1; // one label in ten is wrong
        d.x.push_back({bits, ~bits & ((1ull << cells) - 1)}); d.y.push_back(k ? 2 : 0);
    }
    return d;
}
int main() {
    omp_set_num_threads(4); const int N = 12; int wrong = 0;
    Data d = world(5000, N, 3, 9); Pairs a(N), b(N); // fast pair counts against direct ones
    for (int y = 0; y < 3; y++) { std::vector<Board> z; for (size_t i = 0; i < d.x.size(); i++) if (d.y[i] == y) z.push_back(d.x[i]); if (z.size()) tally2(z.data(), z.size(), y, a); }
    for (size_t i = 0; i < d.x.size(); i++) for (int g = 1; g < N; g++) for (int f = 0; f < g; f++) b.row(f, g)[(cell(d.x[i], f) * 3 + cell(d.x[i], g)) * 3 + d.y[i]]++;
    if (a.c != b.c) { puts("PAIR TALLY MISMATCH"); return 1; }
    puts("rows: hidden squares that matter together. cells: correct per 1000 (900 is the ceiling), states used");
    for (int p = 1; p <= 4; p++) for (int o = 0; o <= 3; o++) {
        int sum = 0, low = 1000, high = 0; u64 states = 0;
        for (int s = 0; s < 5; s++) {
            Data t = world(200000, N, p, 100 + s), h = world(20000, N, p, 900 + s);
            Config c; c.cells = N; c.fixed = true; c.depth = N; c.order = o; c.merge = o == 3 ? TREE : FULL; c.least = 1; c.seed = s + 1; c.chi = 16; c.chi2 = 22;
            Machine m = learn(t, c); int ok = 0; for (size_t i = 0; i < h.x.size(); i++) ok += (m.predict(h.x[i]) > 32768) == (h.y[i] == 2);
            ok /= 20; sum += ok; low = std::min(low, ok); high = std::max(high, ok); states += m.node.size();
        }
        bool want = o == 3 || o >= p - 1, got = low > 800; wrong += want != got;
        printf("matter %d  %-8s mean %d  range %d-%d  states %llu  predicted %s %s\n", p, o == 3 ? "tree" : o == 0 ? "order 0" : o == 1 ? "order 1" : "order 2", sum / 5, low, high, (unsigned long long)states / 5, want ? "solve" : "fail", want == got ? "ok" : "WRONG");
    }
    printf("predictions wrong: %d of 16\n", wrong);
}
