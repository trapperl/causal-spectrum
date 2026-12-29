// World Model V1. One program, one checkpoint.
//   v1 train FILE [pendulum episodes]
//   v1 watch FILE SEED > trace.json      one continuous session, for the viewer
//   v1 check FILE [starts]               the pendulum and its controls
#include <cstdio>
#include "pend.h"
using namespace v1;

static Pend::Path settle(Rig& r, Rng& w) {
    Pend::Path p;
    p.old = Pend::look(r, w).at; r.push(0);
    p.last = Pend::look(r, w).at; r.push(0);
    p.now = Pend::look(r, w).at;
    return p;
}
static void upright(Rig& r, Rng& w) {
    Pend::place(r, w, true);
    r.a1 = M_PI + (r.a1 - M_PI) * 0.6;
    r.a2 = M_PI + (r.a2 - M_PI) * 0.6;
}
constexpr int DEPTH = 6, FUTURES = 32, WIDTH = 6;

static void check(const Memory& m, int N) {
    struct Case { const char* name; int who; double strength; bool dark, deaf, change; };
    const Case cases[] = {
        {"model", 2, 1, 0, 0, 0}, {"model, weak motor", 2, Pend::WEAK, 0, 0, 0},
        {"model, motor changes twice unannounced", 2, 1, 0, 0, 1},
        {"model, lights off for 30 looks, sound on", 2, 1, 1, 0, 0},
        {"model, lights off for 30 looks, sound off", 2, 1, 1, 1, 0},
        {"left and right forecasts swapped", 3, 1, 0, 0, 0},
        {"random pulses", 1, 1, 0, 0, 0}, {"no pulses", 0, 1, 0, 0, 0}};
    std::printf("%-44s %8s %14s\n", "100 looks, paired new starts", "height", "stayed up");
    for (auto& c : cases) {
        std::vector<double> h(N);
        std::vector<int> up(N, 1);
        parallel(N, [&](int e) {
            Rng w(mix(606060, e));
            Rig r;
            upright(r, w);
            r.strength = c.strength;
            auto p = settle(r, w);
            Mind mind(m, e);
            if (c.who == 3) for (int a = 1; a < 5; ++a) mind.swap[a] = a % 2 ? a + 1 : a - 1;
            mind.begin(p);
            for (int t = 0; t < 100; ++t) {
                if (c.change && t == 40) r.strength = Pend::WEAK;
                if (c.change && t == 70) r.strength = 1;
                int a = c.who == 0 ? 0 : c.who == 1 ? w.below(5)
                      : mind.plan(DEPTH, FUTURES, WIDTH, mix(e, t)).act;
                r.push(a);
                auto n = Pend::look(r, w);
                bool dark = c.dark && t >= 30 && t < 60;
                if (c.who > 1) mind.see(a, dark ? nullptr : &n.at, c.deaf ? nullptr : &n.ears);
                h[e] += r.height() / 100;
                if (r.height() < 1) up[e] = 0;
            }
        });
        double a = 0;
        int b = 0;
        for (int e = 0; e < N; ++e) { a += h[e] / N; b += up[e]; }
        std::printf("%-44s %8.2f %9d/%d\n", c.name, a, b, N);
    }
}

static std::string list(const int* v, int n) {
    std::string s = "[";
    for (int i = 0; i < n; ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}
static void watch(const Memory& m, uint64_t seed) {
    Rng w(mix(515151, seed));
    Rig r;
    upright(r, w);
    auto p = settle(r, w);
    Mind mind(m, seed);
    mind.begin(p);
    std::printf("{\"seed\":%llu,\"facts\":{", (unsigned long long)seed);
    bool first = true;
    for (auto& [k, v] : m.facts) { std::printf("%s\"%s\":%lld", first ? "" : ",", k.c_str(), v); first = false; }
    std::printf("},\"steps\":[\n");
    for (int t = 0; t < 150; ++t) {
        if (t == 80) r.strength = Pend::WEAK;
        if (t == 115) r.strength = 1;
        bool dark = t >= 35 && t < 65;
        // Everything in "plans" is printed before the rig moves.
        auto plan = mind.plan(DEPTH, FUTURES, WIDTH, mix(seed, t), true);
        std::printf("%s{\"t\":%d,\"dark\":%d,\"act\":%d,\"plans\":[", t ? ",\n" : "", t, dark, plan.act);
        for (int a = 0; a < Pend::ACTS; ++a) {
            auto& b = plan.best[a];
            std::printf("%s{\"score\":%lld,\"acts\":%s,\"film\":[", a ? "," : "",
                        b.sum * 10 / (i64(DEPTH) * FUTURES * 1024), list(b.acts.data(), DEPTH).c_str());
            for (int k = 0; k < 10; ++k) {
                std::printf("%s[", k ? "," : "");
                for (int d = 0; d < DEPTH; ++d) std::printf("%s%s", d ? "," : "", list(b.film[k][d].data(), 4).c_str());
                std::printf("]");
            }
            std::printf("]}");
        }
        r.push(plan.act);
        auto n = Pend::look(r, w);
        mind.see(plan.act, dark ? nullptr : &n.at, &n.ears);
        int ears[4] = {n.ears[0], n.ears[1], n.ears[2], n.ears[3]};
        std::printf("],\"real\":%s,\"ears\":%s,\"strong\":%d,\"weakmotor\":%d,\"bits\":%lld,\"goal\":%d,\"guess\":[",
                    list(n.at.data(), 4).c_str(), list(ears, 4).c_str(), mind.share(int(m.facts.at("viewer label, strong kind"))),
                    r.strength < 1, mind.surprise * 10 >> 16, n.goal);
        for (int k = 0; k < 24; ++k)
            std::printf("%s%s", k ? "," : "", list(mind.any(w).p.now.data(), 4).c_str());
        std::printf("]}");
    }
    std::printf("\n]}\n");
}

int main(int c, char** v) try {
    std::string op = c > 2 ? v[1] : "";
    if (op == "train") {
        Memory m;
        Pend::teach(m, c > 3 ? std::atoi(v[3]) : 60000, 40, 3);
        m.save(v[2]);
        for (auto& l : m.laws) std::printf("%-22s %6zu rows, %lld observations, %lld tests tried, %lld kept\n",
                                           l.name.c_str(), l.nodes.size(), l.seen, l.tried, l.kept);
        for (auto& [k, x] : m.facts) std::printf("%s: %lld\n", k.c_str(), x);
    } else if (op == "watch") watch(Memory::load(v[2]), c > 3 ? std::atoi(v[3]) : 1);
    else if (op == "check") check(Memory::load(v[2]), c > 3 ? std::atoi(v[3]) : 64);
    else { std::fprintf(stderr, "v1 train|watch|check FILE ...\n"); return 2; }
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
