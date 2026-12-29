// World Model V1. One program, one checkpoint.
//   v1 train FILE [pendulum episodes] [pictures]
//   v1 watch FILE SEED > trace.json      one continuous session, for the viewer
//   v1 check FILE [starts]               the pendulum and its controls
//   v1 name FILE PICTURES [plain]        name and finish pictures it has not seen; plain takes no shortcuts
//   v1 draw FILE PICTURES > art.json     drawings and finished halves, for pictures.py
//   v1 swap FILE PICTURES                how often the exact swap rule applies to dials
//   v1 speed FILE PICTURES               does the swap rule save work, and is every answer the same
//   v1 broken PICTURES NEW-PICTURES      the same picture test with parts broken
// A pictures file is one byte of name, then 32 x 32 bytes of light, repeated.
#include <chrono>
#include <cstdio>
#include "pict.h"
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

constexpr int DIALS = 96, KINDS = 64;
static std::vector<char> left_half() {
    std::vector<char> k(Pict::D);
    for (int i = 0; i < Pict::D; ++i) k[i] = i % Pict::SIDE < Pict::SIDE / 2;
    return k;
}
static void name(const char* who, const Memory& m, const std::vector<Pict::Page>& p, bool plain = false) {
    Pict f = Pict::from(m);
    Eye eye(m, f, plain ? Quick::Original : Quick::Swaps);
    int N = int(p.size());
    auto known = left_half();
    std::vector<std::array<i64,5>> r(N);
    parallel(N, [&](int i) {
        auto a = f.turn(p[i]);
        auto q = eye.read(a);
        auto s = f.show(a);
        auto h = eye.finish(p[i], known);
        r[i] = {std::max_element(q.belief.begin(), q.belief.end()) - q.belief.begin() == p[i].name, 0, 0, 0, 0};
        for (int c = 0; c < Pict::D; ++c) {
            int t = p[i].v[c];
            r[i][1] += std::abs(t - s.v[c]);
            if (known[c]) continue;
            r[i][2] += std::abs(t - h.v[c]);
            r[i][3] += std::abs(t - f.mean[c] / Pict::FINE);
            r[i][4] += std::abs(t - p[i].v[c / 32 * 32 + 31 - c % 32]);
        }
    });
    std::array<i64,5> t{};
    for (auto& q : r) for (int j = 0; j < 5; ++j) t[j] += q[j];
    double full = double(N) * Pict::D * Pict::FULL / 100;  // percent of full scale
    std::printf("%-28s named %lld/%d | recall off by %.1f%% | hidden half off by %.1f%% (average picture %.1f%%, mirror %.1f%%)\n",
                who, t[0], N, t[1] / full, t[2] * 2 / full, t[3] * 2 / full, t[4] * 2 / full);
}
// How often the exact swap rule applies to dials, and a check that swapping
// never moves a later forecast.
static void swap(const Memory& m, const std::vector<Pict::Page>& p) {
    Pict f = Pict::from(m);
    Eye eye(m, f);
    int N = int(p.size());
    std::vector<std::vector<int>> code(N, std::vector<int>(f.dials));
    std::vector<int> kind(N);
    parallel(N, [&](int i) {
        auto a = f.turn(p[i]);
        kind[i] = eye.read(a).kind;
        for (int k = 0; k < f.dials; ++k) code[i][k] = f.code(k, a[k], f.recall[size_t(kind[i]) * f.dials + k]);
    });
    struct Tally { i64 groups = 0, pairs = 0, proven = 0, near = 0, far = 0, moved = 0; std::string first; };
    std::vector<Tally> r(f.dials);
    parallel(f.dials, [&](int k) {
        auto g = f.swaps(m, k);
        auto& q = r[k];
        q.groups = *std::max_element(g.begin(), g.end()) + 1;
        Rng w(mix(2718, k));
        for (int i = 0; i < N; ++i) {
            int c = code[i][k], d = code[(i + 1) % N][k];
            if (c != d) { ++q.pairs; q.proven += g[c] == g[d]; }
            d = w.below(Pict::K);
            if (c == d || g[c] != g[d]) continue;
            auto x = code[i], y = x;
            y[k] = d;
            const int32_t* e = &f.recall[size_t(kind[i]) * f.dials];
            for (int j = k + 1; j < f.dials; ++j) {
                Sym s[Pict::F + 4], t[Pict::F + 4];
                if (j > k + 1) x[j-1] = y[j-1] = w.below(Pict::K);  // any continuation
                f.context(j, kind[i], e, x.data(), s);
                f.context(j, kind[i], e, y.data(), t);
                auto a = eye.dial[j]->ask(s), b = eye.dial[j]->ask(t);
                ++(j - k <= Pict::BACK ? q.near : q.far);
                if (std::equal(a, a + Pict::K, b)) continue;
                if (!q.moved++) q.first = "dial " + std::to_string(k) + ", settings " + std::to_string(c) + " and " + std::to_string(d) +
                    ", picture " + std::to_string(i) + ", forecast of dial " + std::to_string(j);
            }
        }
    });
    Tally t;
    for (int k = 0; k < f.dials; ++k) {
        if (k + 1 < f.dials) { t.groups += r[k].groups; t.pairs += r[k].pairs; t.proven += r[k].proven; }  // the last has no future
        t.near += r[k].near; t.far += r[k].far; t.moved += r[k].moved;
        if (t.first.empty()) t.first = r[k].first;
    }
    std::printf("settings %d per dial, groups left after proven swaps %.1f\n", Pict::K, double(t.groups) / std::max(1, f.dials - 1));
    if (!t.pairs) std::printf("coverage, neighboring pictures: no differing settings\n");
    else std::printf("coverage, neighboring pictures: %lld differing settings, %lld proven interchangeable (%.1f%%)\n", t.pairs, t.proven, 100.0 * t.proven / t.pairs);
    std::printf("check, random continuations: %lld forecasts that can still read the dial, %lld changed\n", t.near + 0, t.moved);
    std::printf("beyond %d dials the setting is out of reach: %lld more forecasts, equal by construction\n", Pict::BACK, t.far);
    if (t.moved) throw std::runtime_error("a certified swap changed a forecast: " + t.first);
}
static void speed(const Memory& m, const std::vector<Pict::Page>& p) {
    using Clock = std::chrono::steady_clock;
    auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    Pict f = Pict::from(m);
    int N = int(p.size());
    const char* who[4] = {"original", "prepared", "literal", "swaps"};
    std::vector<Eye> eye;
    for (int i = 0; i < 4; ++i) {
        auto t = Clock::now();
        eye.emplace_back(m, f, Quick::Mode(i));
        if (i == 3) std::printf("setup %.1f ms, tables %zu bytes, prices %zu bytes\n", since(t), eye[3].quick.tables(), eye[3].quick.prices());
    }
    // 1. Same answers, everywhere.
    std::vector<std::vector<char>> mask(3, left_half());
    for (int c = 0; c < Pict::D; ++c) { mask[1][c] = c < Pict::D / 2; mask[2][c] = (c / 32 / 4 + c % 32 / 4) % 2; }
    std::vector<std::string> bad(N * 2);
    parallel(N, [&](int i) {
        for (int w = 1; w < 4; ++w) {
            if (bad[i].empty()) bad[i] = differ(eye[0], eye[w], p[i], mask[i % 3]);
            if (bad[N + i].empty()) bad[N + i] = differ(eye[0], eye[w], i % 3, mix(99, i));
        }
    });
    for (int i = 0; i < 2 * N; ++i) if (!bad[i].empty()) throw std::runtime_error("the shortcut changed " + bad[i] + ", case " + std::to_string(i));
    std::printf("same answers: %d pictures read and finished, %d drawn, no difference in any mode\n", N, N);
    // 2. Where the work went.
    std::vector<std::array<i64,5>> tally(N);
    parallel(N, [&](int i) {
        auto a = f.turn(p[i]);
        for (int kind : f.leaves) {
            std::vector<std::array<int,2>> x, y;
            eye[2].cost(a, kind, &x);
            eye[3].cost(a, kind, &y);
            for (int k = 0; k < f.dials; ++k) {
                bool asks = false;
                for (int s = 0; s < std::min(k, +Pict::BACK) && !asks; ++s)
                    for (auto& n : eye[0].dial[k]->nodes) asks = asks || Pict::reads(n, 5 + s);
                ++tally[i][!asks ? 0 : !x[k][1] ? 1 : !y[k][1] ? 2 : 3];
            }
        }
    });
    std::array<i64,4> t{};
    for (auto& q : tally) for (int j = 0; j < 4; ++j) t[j] += q[j];
    double all = double(t[0] + t[1] + t[2] + t[3]) / 100;
    std::printf("forecasts needed to read: %.0f\n  law never looks back   %5.1f%%\n  nothing it reads moved %5.1f%%\n  extra, by swap rule    %5.1f%%\n  still looked up        %5.1f%%\n",
                all * 100, t[0] / all, t[1] / all, t[2] / all, t[3] / all);
    // 3. Time, one thread, order alternating. The first pass warms up.
    int M = std::min(N, 100);
    std::vector<std::vector<int32_t>> a;
    for (auto& q : p) a.push_back(f.turn(q));
    volatile i64 sink = 0;
    const char* what[5] = {"read", "turn and read", "finish", "draw", "all three, all threads"};
    std::vector<double> ms[5][4];
    for (int pass = 0; pass < 8; ++pass)
        for (int o = 0; o < 4; ++o) {
            int w = pass % 2 ? 3 - o : o;
            const Eye& e = eye[w];
            double r[5];
            i64 s = 0;
            auto z = Clock::now();
            for (int i = 0; i < M; ++i) s += e.read(a[i]).cost;
            r[0] = since(z) / M; z = Clock::now();
            for (int i = 0; i < M; ++i) s += e.read(f.turn(p[i])).cost;
            r[1] = since(z) / M; z = Clock::now();
            for (int i = 0; i < M / 4; ++i) s += e.finish(p[i], mask[0]).v[31];
            r[2] = since(z) / (M / 4); z = Clock::now();
            for (int i = 0; i < M * 4; ++i) s += e.draw(i % 3, i, 3).v[0];
            r[3] = since(z) / (M * 4); z = Clock::now();
            std::vector<i64> each(N);
            parallel(N, [&](int i) { auto q = f.turn(p[i]); each[i] = e.read(q).cost + f.show(q).v[0] + e.finish(p[i], mask[0]).v[31]; });
            r[4] = since(z);
            for (auto q : each) s += q;
            sink = sink + s;
            if (pass) for (int j = 0; j < 5; ++j) ms[j][w].push_back(r[j]);
        }
    std::printf("%-24s", "ms, median (low-high)");
    for (auto w : who) std::printf(" %22s", w);
    for (int j = 0; j < 5; ++j) {
        std::printf("\n%-24s", what[j]);
        for (auto& q : ms[j]) { std::sort(q.begin(), q.end()); std::printf(" %8.3f (%.3f-%.3f)", q[3], q[0], q[6]); }
    }
    std::printf("\n");
}
static void broken(const std::string& train, const std::string& fresh) {
    auto a = Pict::open(train), b = Pict::open(fresh);
    const char* who[4] = {"model", "cells from other pictures", "kinds shuffled", "one kind per name"};
    for (int i = 0; i < 4; ++i) {
        Memory m;
        Pict f;
        f.teach(m, a, 7, DIALS, i == 3 ? 1 : KINDS, i < 3 ? i : 0);
        name(who[i], m, b);
    }
}
static void draw(const Memory& m, const std::vector<Pict::Page>& p) {
    Pict f = Pict::from(m);
    Eye eye(m, f);
    auto known = left_half();
    auto put = [](const Pict::Page& q, const char* end) {
        std::printf("\"");
        for (int x : q.v) std::printf("%02x", x * 2);
        std::printf("\"%s", end);
    };
    std::printf("{\"drawn\":[\n");
    for (int n = 0; n < Pict::NAMES; ++n) for (int i = 0; i < 16; ++i) put(eye.draw(n, mix(42, n * 100 + i), 3), n == 2 && i == 15 ? "],\n" : ",\n");
    std::printf("\"finished\":[\n");
    int N = std::min<int>(12, int(p.size()));
    for (int i = 0; i < N; ++i) {
        auto q = eye.read(f.turn(p[i]));
        std::printf("{\"name\":%d,\"belief\":[%d,%d,%d],\"real\":", p[i].name, q.belief[0], q.belief[1], q.belief[2]);
        put(p[i], ",\"recall\":");
        put(f.show(f.turn(p[i])), ",\"half\":");
        put(eye.finish(p[i], known), i + 1 < N ? "},\n" : "}]}\n");
    }
}

int main(int c, char** v) try {
    std::string op = c > 2 ? v[1] : "";
    if (op == "train") {
        Memory m;
        Pend::teach(m, c > 3 ? std::atoi(v[3]) : 60000, 40, 3);
        if (c > 4) { Pict f; f.teach(m, Pict::open(v[4]), 7, DIALS, KINDS); }
        m.save(v[2]);
        for (auto& l : m.laws) if (l.name.compare(0, 5, "dial ")) std::printf("%-22s %6zu rows, %lld observations, %lld tests tried, %lld kept\n",
                                           l.name.c_str(), l.nodes.size(), l.seen, l.tried, l.kept);
        for (auto& [k, x] : m.facts) std::printf("%s: %lld\n", k.c_str(), x);
    } else if (op == "watch") watch(Memory::load(v[2]), c > 3 ? std::atoi(v[3]) : 1);
    else if (op == "check") check(Memory::load(v[2]), c > 3 ? std::atoi(v[3]) : 64);
    else if (op == "name" && c > 3) name("model", Memory::load(v[2]), Pict::open(v[3]), c > 4);
    else if (op == "draw" && c > 3) draw(Memory::load(v[2]), Pict::open(v[3]));
    else if (op == "swap" && c > 3) swap(Memory::load(v[2]), Pict::open(v[3]));
    else if (op == "speed" && c > 3) speed(Memory::load(v[2]), Pict::open(v[3]));
    else if (op == "broken" && c > 3) broken(v[2], v[3]);
    else { std::fprintf(stderr, "v1 train|watch|check|name|draw|swap|speed|broken FILE ...\n"); return 2; }
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
