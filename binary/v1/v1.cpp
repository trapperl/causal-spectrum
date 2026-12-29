// World Model V1. The unified stream commands use their own restart format.
//   v1 world train OUT INPUT     (- reads a continuous binary stream)
//   v1 world live FILE|-         (online learning and decisions)
//   v1 context train OUT DATA WIDTH STRIDE [WALK [NOISE [BASE]]]
//   v1 train FILE [pendulum episodes] [pictures] [navigation] [chess games per round]
//   v1 watch FILE SEED > trace.json      one continuous session, for the viewer
//   v1 check FILE [starts]               the pendulum and its controls
//   v1 name FILE PICTURES [plain]        name and finish pictures it has not seen; plain takes no shortcuts
//   v1 draw FILE PICTURES > art.json     drawings and finished halves, for pictures.py
//   v1 swap FILE PICTURES                how often the exact swap rule applies to dials
//   v1 speed FILE PICTURES               does the swap rule save work, and is every answer the same
//   v1 chess FILE [games]                chess against random play and a scrambled version of itself
//   v1 scramble FILE OUT                 a copy whose chess judgment learned shuffled results
//   v1 look FILE DEPTH MOVE...           a position: its moves, what it expects, likely replies
//   v1 serve FILE DEPTH                  answer moves on standard input, for the match script
//   v1 ahead FILE NAVIGATION             what comes into view next, on starts not trained on
//   v1 transfer PICTURES NAVIGATION [open]  can photos improve the next camera forecast;
//                                        open also scores the held-back starts, once settings are fixed
//   v1 broken PICTURES NEW-PICTURES      the same picture test with parts broken
//   v1 parts PICTURES NEW-PICTURES TEXT NEW-TEXT [OUT]
//                                        parts found from the original bytes, against raw bytes,
//                                        one level of parts and random parts; OUT keeps the parts
//                                        checkpoint and OUT.art the drawings (not used by train)
// A text file is documents separated by zero bytes.
// A pictures file is one byte of name, then 32 x 32 bytes of light, repeated.
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include "chess.h"
#include "nav.h"
#include "parts.h"
#include "../context/command.h"
#include "../world/command.h"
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
static void chess(const Memory& m, int games) {
    const Law &win = m[Chess::WIN], &played = m[Chess::PLAYED];
    auto say = [](const char* who, const Chess::Tally& t) { std::printf("%-46s won %4d  drew %4d  lost %4d   score %.1f%%\n", who, t.win, t.draw, t.loss, 100 * t.score()); };
    auto own = Chess::games(&win, 1, 20000, 424242, 10);  // the same games teach a true and a scrambled copy
    Law fair = Chess::outcomes(own, 5), bad = Chess::outcomes(own, 5, true);
    say("one move ahead, against random play", Chess::match(&win, 1, nullptr, 1, games, 1001));
    say("two moves ahead, against one", Chess::match(&win, 2, &win, 1, games, 1002));
    say("copy taught true results, against random play", Chess::match(&fair, 1, nullptr, 1, games, 1003));
    say("copy taught shuffled results, same", Chess::match(&bad, 1, nullptr, 1, games, 1003));
    say("true copy against shuffled copy", Chess::match(&fair, 1, &bad, 1, games, 1004));
    // Replies in games never trained on.
    auto fresh = Chess::games(&win, 1, 2000, 515151, 10);
    const Rules& r = Rules::get();
    std::vector<std::array<double,4>> t(fresh.size());
    parallel(int(fresh.size()), [&](int e) {
        Board p = r.start();
        for (size_t k = 0; k < fresh[e].moves.size(); ++k) {
            if (fresh[e].chosen[k]) {
                auto q = Chess::expect(played, p, k ? fresh[e].moves[k-1] : -1);
                size_t at = 0;
                while (q[at].second != fresh[e].moves[k]) ++at;
                t[e][0] += 1; t[e][1] += at == 0; t[e][2] += at < 3; t[e][3] += 1.0 / q.size();
            }
            p = r.play(p, fresh[e].moves[k]);
        }
    });
    std::array<double,4> a{};
    for (auto& q : t) for (int j = 0; j < 4; ++j) a[j] += q[j];
    std::printf("reply forecast on new games: first guess right %.1f%%, in the first three %.1f%%, a blind guess %.1f%% (%.0f moves)\n", 100*a[1]/a[0], 100*a[2]/a[0], 100*a[3]/a[0], a[0]);
}
static void look(const Memory& m, int depth, const std::vector<std::string>& moves) {
    const Rules& r = Rules::get();
    Board p = r.start();
    std::vector<std::pair<int,Board>> l;
    for (auto& s : moves) {
        r.moves(p, l);
        auto at = std::find_if(l.begin(), l.end(), [&](auto& q) { return Rules::text(q.first) == s; });
        if (at == l.end()) throw std::runtime_error("not a legal move here: " + s);
        p = at->second;
    }
    Chess::Player me;
    me.win = &m[Chess::WIN];
    me.depth = depth;
    Rng g(p.key);
    auto t = me.think(p, g, true);
    if (t.empty()) { std::printf("the game is over\n"); return; }
    auto show = [&](const Chess::Player::Thought& q) {
        std::printf("  %-6s expected result %+.3f, line", Rules::text(q.move).c_str(), q.value / double(UNIT));
        for (int k : q.line) std::printf(" %s", Rules::text(k).c_str());
        std::printf("\n");
    };
    std::printf("%s to move, %zu legal moves, %lld boards read\n", p.turn > 0 ? "White" : "Black", t.size(), me.looked);
    for (size_t i = 0; i < std::min<size_t>(3, t.size()); ++i) show(t[i]);
    Board q = r.play(p, t[0].move);
    std::printf("likely replies to %s:", Rules::text(t[0].move).c_str());
    auto e = Chess::expect(m[Chess::PLAYED], q, t[0].move);
    for (size_t i = 0; i < std::min<size_t>(3, e.size()); ++i) std::printf(" %s %.0f%%", Rules::text(e[i].second).c_str(), 100.0 * e[i].first / UNIT);
    std::printf("\n");
}
// One line in: every move so far. One line out: move, value, runner-up, its value, expected line.
static void serve(const Memory& m, int depth) {
    const Rules& r = Rules::get();
    std::string s;
    while (std::getline(std::cin, s) && s != "Q") {
        std::istringstream in(s);
        Board p = r.start();
        std::vector<uint64_t> past;
        std::vector<std::pair<int,Board>> l;
        for (int k; in >> k;) {
            r.moves(p, l);
            auto at = std::find_if(l.begin(), l.end(), [&](auto& q) { return q.first == k; });
            if (at == l.end()) throw std::runtime_error("illegal move in request");
            past.push_back(p.key);
            p = at->second;
        }
        Chess::Player me;
        me.win = &m[Chess::WIN];
        me.depth = depth;
        for (auto k : past) if (std::count(past.begin(), past.end(), k) >= 2) me.seen.push_back(k);
        Rng g(p.key);
        auto t = me.think(p, g);
        std::cout << t[0].move << ' ' << t[0].value << ' ' << (t.size() > 1 ? t[1].move : 0) << ' ' << (t.size() > 1 ? t[1].value : 0);
        for (int k : t[0].line) std::cout << ' ' << k;
        std::cout << std::endl;
    }
}
static void ahead(const Memory& m, const std::string& nav) {
    auto s = Nav::open(nav);
    auto pool = Nav::pools(s, 41);
    const Law& l = m[Nav::LAW];
    auto say = [](const char* who, const Nav::Score& r) { std::printf("%-44s loss %.4f  right %.1f%%\n", who, r.mean, 100 * r.right); };
    std::printf("tuning starts, not trained on: %ld. The held-back starts stay closed.\n", long(std::count(pool.begin(), pool.end(), 2)));
    say("model", Nav::score(l, nullptr, s, pool, 2));
    auto odd = s;
    for (auto& e : odd) for (auto& q : e.shots) { for (int h : {0, 9}) std::swap(q.plan[h], q.plan[h+1]); }
    say("told the turns the wrong way round", Nav::score(l, nullptr, odd, pool, 2));
    Law flat("commonest", 3, Nav::fields());
    for (size_t e = 0; e < s.size(); ++e) if (pool[e] < 2)
        for (size_t t = 0; t < s[e].shots.size(); ++t) if (s[e].shots[t].whole)
            for (int c = 0; c < 12; ++c) { auto a = Nav::ask(s[e], int(t), c); flat.count(a.x, a.y); }
    flat.settle();
    say("ignores the view, commonest change", Nav::score(flat, nullptr, s, pool, 2));
    // How much of this is just knowing where the route is by now?
    Sheet q;
    q.F = 3;
    Law by("time and place", 3, {"time", "row", "column"});
    for (size_t e = 0; e < s.size(); ++e) if (pool[e] < 2)
        for (size_t t = 0; t < s[e].shots.size(); ++t) if (s[e].shots[t].whole)
            for (int c = 0; c < 12; ++c) { auto a = Nav::ask(s[e], int(t), c); Sym x[4] = {a.x[7], a.x[0], a.x[1], 0}; q.add(x, a.y, uint32_t(e)); }
    by.grow(q, 7);
    i64 right = 0, n = 0;
    double loss = 0;
    int starts = 0;
    for (size_t e = 0; e < s.size(); ++e) if (pool[e] == 2) {
        double b = 0; int k = 0;
        for (size_t t = 0; t < s[e].shots.size(); ++t) if (s[e].shots[t].whole)
            for (int c = 0; c < 12; ++c) {
                auto a = Nav::ask(s[e], int(t), c);
                Sym x[4] = {a.x[7], a.x[0], a.x[1], 0};
                int32_t r[3];
                Link::allow(by.ask(x), 3, a.can, r);
                for (int y = 0; y < 3; ++y) { double d = (y == a.y) - r[y] / double(UNIT); b += d * d; }
                right += std::max_element(r, r + 3) - r == a.y; ++n; ++k;
            }
        if (k) { loss += b / k; ++starts; }
    }
    std::printf("%-44s loss %.4f  right %.1f%%\n", "blind, knows only the time on the route", loss / starts, 100.0 * right / n);
    i64 cost = 0, plain = 0, asked = 0, gone = 0, all = 0;
    for (int pass = 0; pass < 2; ++pass)
        for (size_t e = 0; e < s.size(); ++e) if (pool[e] == 2)
            for (size_t t = 0; t < s[e].shots.size(); ++t) if (s[e].shots[t].due) {
                int y = s[e].shots[t].whole;
                if (!pass) { ++all; gone += !y; continue; }
                auto a = Nav::ask(s[e], int(t), 0);
                cost += bits(m["camera returns"].ask(a.x)[y]);
                plain += bits(i64(y ? all - gone : gone) * UNIT / all);
                ++asked;
            }
    std::printf("will there be a next view: %.4f bits each, against %.4f for a constant guess (%lld asked)\n", cost / 65536.0 / asked, plain / 65536.0 / asked, asked);
}
static void transfer(const std::string& photos, const std::string& nav, bool open) {
    auto p = Pict::open(photos);
    auto s = Nav::open(nav);
    auto pool = Nav::pools(s, 41);
    int many[4] = {}, turns[3] = {}, views = 0, last = 0;
    for (size_t e = 0; e < s.size(); ++e) {
        ++many[pool[e]];
        for (auto& q : s[e].shots) { q.whole ? ++views : ++last; if (q.whole) ++turns[Nav::turn(q)]; }
    }
    std::printf("starts: base %d, correction %d, selection %d, held back %d\n", many[0], many[1], many[2], many[3]);
    std::printf("views with a full interval after them %d, without %d; planned turn left %d, none %d, right %d\n", views, last, turns[0], turns[1], turns[2]);
    std::vector<Nav::Patch> seen, own;
    for (size_t e = 0; e < p.size(); ++e) Nav::patches(p[e], int(e), seen);
    for (size_t e = 0; e < s.size(); ++e) if (!pool[e]) for (auto& q : s[e].shots) Nav::patches(q, int(e), own);
    Law base = Nav::fit(s, pool, 0, 7), full = Nav::fit(s, pool, 1, 7);
    std::printf("local law %zu rows, refit on base and correction %zu rows\n", base.nodes.size(), full.nodes.size());
    std::vector<Link> k(6);
    std::vector<double> chosen(6);
    for (int i = 0; i < 6; ++i) {
        k[i] = Nav::link(base, Nav::Source(i), i == Nav::Own ? own : seen, s, pool);
        chosen[i] = Nav::choose(k[i], base, s, pool);
    }
    int usable = 0;
    for (int x = 0; x < Nav::PATTERNS; ++x) usable += k[0].usable(x);
    std::printf("patterns with at least %d photos behind them: %d of %d\n", PRIOR, usable, Nav::PATTERNS);
    std::printf("selection starts, loss: link off %.6f, refit %.6f\n", Nav::score(base, nullptr, s, pool, 2).mean, Nav::score(full, nullptr, s, pool, 2).mean);
    for (int i = 0; i < 6; ++i) std::printf("  %-26s %.6f  strength %d/16, shrinkage %d\n", Nav::NAMED[i], chosen[i], k[i].strength, k[i].tau);
    if (!open) { std::printf("held-back starts not opened\n"); return; }
    auto live = Nav::score(base, &k[0], s, pool, 3);
    std::printf("\nheld-back starts %zu\n%-26s %9s %9s %12s %9s   %s\n", live.each.size(), "", "loss", "photos", "starts won", "p", "changed  right   left / none / right turn");
    auto row = [&](const char* who, const Nav::Score& o, bool rival) {
        int win = 0, lose = 0;
        for (size_t i = 0; i < o.each.size(); ++i) { win += live.each[i] < o.each[i]; lose += live.each[i] > o.each[i]; }
        double tail = 0, n = win + lose;
        for (int i = win; i <= n; ++i) tail += std::exp(std::lgamma(n + 1) - std::lgamma(i + 1) - std::lgamma(n - i + 1) - n * std::log(2.0));
        char versus[64] = "";
        if (rival) std::snprintf(versus, sizeof versus, "%+8.3f%% %6d-%-5d %9.4f", 100 * (live.mean / o.mean - 1), win, lose, std::min(1.0, tail));
        std::printf("%-26s %9.6f %-32s %6.1f%% %5.1f%%  %.5f %.5f %.5f\n", who, o.mean, versus, 100 * o.moved, 100 * o.right, o.turn[0], o.turn[1], o.turn[2]);
    };
    row("photos", live, false);
    row("link off", Nav::score(base, nullptr, s, pool, 3), true);
    row("refit, no link", Nav::score(full, nullptr, s, pool, 3), true);
    for (int i = 1; i < 6; ++i) row(Nav::NAMED[i], Nav::score(base, &k[i], s, pool, 3), true);
    // One forecast with and without the photos. No image, place or start is named.
    for (size_t e = 0; e < s.size(); ++e) if (pool[e] == 3)
        for (size_t t = 0; t < s[e].shots.size(); ++t) if (s[e].shots[t].whole)
            for (int c = 0; c < 12; ++c) {
                auto a = Nav::ask(s[e], int(t), c);
                int32_t on[3], off[3];
                if (!Nav::forecast(base, &k[0], a, on)) continue;
                Nav::forecast(base, nullptr, a, off);
                std::printf("example: pattern %d, %s turn, %d photos, %lld earlier navigation answers\n  local %.4f %.4f %.4f\n  live  %.4f %.4f %.4f\n  then it got %s\n",
                    a.pattern, a.turn == 0 ? "left" : a.turn == 1 ? "no" : "right", k[0].support[a.pattern], k[0].n[a.turn * Nav::PATTERNS + a.pattern],
                    off[0] / double(UNIT), off[1] / double(UNIT), off[2] / double(UNIT), on[0] / double(UNIT), on[1] / double(UNIT), on[2] / double(UNIT),
                    a.y == 0 ? "darker" : a.y == 1 ? "no different" : "brighter");
                return;
            }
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

// A43: parts found from original bytes. Bits per byte on pictures and text it
// has not seen, against raw bytes and broken versions of the same route.
static double raw_bytes(const std::vector<Tree::Photo>& a, const std::vector<Tree::Photo>& b) {
    // A causal law on the bytes themselves: the high half of each byte, then the low half.
    auto ask = [](const Tree::Raw& p, int i, Sym* x) {
        int r = i / 32, q = i % 32;
        auto g = [&](int y, int z) { return y < 0 || z < 0 || z > 31 ? Sym(0) : Sym(p[y * 32 + z]); };
        Sym s[10] = {Sym(r), Sym(q), g(r, q - 1), g(r - 1, q), g(r - 1, q - 1), g(r - 1, q + 1), g(r, q - 2), g(r - 2, q),
                     Sym((g(r, q - 1) + g(r - 1, q)) / 2), 0};
        std::copy(s, s + 10, x);
    };
    std::vector<Law> l{Law("high", 16, std::vector<std::string>(10, "f")), Law("low", 16, std::vector<std::string>(10, "f"))};
    parallel(2, [&](int h) {
        Sheet s; s.F = 10;
        for (size_t e = 0; e < a.size(); ++e) {
            Rng g(e);
            for (int k = 0; k < 250; ++k) {
                int i = g.below(1024); Sym x[10]; ask(a[e].v, i, x);
                if (h) x[9] = a[e].v[i] / 16;
                s.add(x, h ? a[e].v[i] % 16 : a[e].v[i] / 16, e);
            }
        }
        l[h].grow(s, 7);
    });
    std::vector<double> z(b.size());
    parallel(int(b.size()), [&](int e) {
        for (int i = 0; i < 1024; ++i) {
            Sym x[10]; ask(b[e].v, i, x);
            z[e] += bits(l[0].ask(x)[b[e].v[i] / 16]); x[9] = b[e].v[i] / 16;
            z[e] += bits(l[1].ask(x)[b[e].v[i] % 16]);
        }
    });
    double t = 0; for (double q : z) t += q;
    return t / 65536 / b.size() / 1024;
}

static std::vector<std::string> documents(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("no text at " + path);
    std::vector<std::string> out; std::string s;
    while (std::getline(f, s, '\0')) if (!s.empty()) out.push_back(s);
    return out;
}

static void parts(const std::string& pics, const std::string& dev, const std::string& text, const std::string& tdev, const char* out) {
    auto a = Tree::open(pics), b = Tree::open(dev);
    int N = int(b.size()), H = std::min(N, 150);
    std::vector<char> half(Tree::D);
    for (int i = 0; i < Tree::D; ++i) half[i] = i % 32 < 16;
    std::printf("pictures: %zu to learn from, %d new\n%-28s %9s %9s %11s\n", a.size(), N, "", "bits/byte", "named", "left half");
    std::printf("%-28s %9.3f\n", "raw bytes, causal law", raw_bytes(a, b));
    const char* label[3] = {"parts found from bytes", "random parts, same shape", "one level of parts only"};
    Tree keep;
    for (int how = 0; how < 3; ++how) {
        Tree t = Tree::teach(a, 7, Tree::How(how));
        if (how == 2) t.loosen();
        std::vector<double> z(N); std::vector<int> ok(N), hk(N);
        i64 tot = t.names[0] + t.names[1] + t.names[2];
        parallel(N, [&](int e) {
            std::array<i64,3> c; i64 best = 1LL << 60; int w = 0;
            for (int k = 0; k < 3; ++k) { c[k] = t.cost(b[e].v, k) + lg(tot) - lg(t.names[k]); if (c[k] < best) best = c[k], w = k; }
            double s = 0; for (i64 x : c) s += std::exp2(-double(x - best) / 65536);
            z[e] = best / 65536.0 - std::log2(s); ok[e] = w == b[e].name;
            if (how != 2 && e < H) { auto q = t.recognize(b[e].v, half); hk[e] = int(std::max_element(q.begin(), q.end()) - q.begin()) == b[e].name; }
        });
        double s = 0; int o = 0, h = 0;
        for (int e = 0; e < N; ++e) s += z[e], o += ok[e], h += hk[e];
        std::printf("%-28s %9.3f %5d/%d", label[how], s / N / Tree::D, o, N);
        if (how != 2) std::printf(" %7d/%d", h, H);
        std::printf("\n");
        if (how == 0) keep = std::move(t);
    }
    std::printf("byte groups found (light values 0-255):");
    for (int r = 0, x = 0; x < 256; r = keep.leaf[x]) {
        int y = x; while (y + 1 < 256 && keep.leaf[y + 1] == keep.leaf[x]) ++y;
        std::printf(" %d-%d", x, y); x = y + 1;
        (void)r;
    }
    std::printf("\nparts reused, by level: ");
    for (int l = 1; l <= Tree::LEVELS; ++l) {
        std::vector<i64> seen(Tree::T);
        int P = Tree::places(l);
        for (int p = 0; p < P; ++p) for (int u = 0; u < Tree::T; ++u) seen[u] += keep.count[l].empty() ? 0 : keep.count[l][p * Tree::T + u];
        int kinds = 0; i64 n = 0; for (i64 q : seen) kinds += q > 0, n += q;
        std::printf("%slevel %d: %d groupings seen %lld times, 16 parts", l > 1 ? "; " : "", l, kinds, n);
    }
    std::printf("\n");

    auto ta = documents(text), tb = documents(tdev);
    i64 na = 0; for (auto& s : ta) na += s.size();
    std::printf("\ntext: %zu documents (%lld bytes) to learn from, %zu new\n", ta.size(), na, tb.size());
    auto role = Stream::alike(ta, 16);
    std::vector<Stream> m(3);
    m[1].roles = m[2].roles = 16; m[1].role = role;
    { auto z = Alike::shuffled(std::vector<int>(role.begin(), role.end()), 3); m[2].role.assign(z.begin(), z.end()); }
    parallel(3, [&](int i) { for (auto& s : ta) m[i].learn(s); });
    const char* name[3] = {"bytes only", "with byte groups found", "with random byte groups"};
    for (int i = 0; i < 3; ++i) {
        std::vector<Stream::Score> r(tb.size());
        parallel(int(tb.size()), [&](int k) { r[k] = m[i].score(tb[k]); });
        double z = 0; i64 w = 0, n = 0; for (auto& q : r) z += q.bits, w += q.right, n += q.n;
        std::printf("%-28s %9.3f bits/byte, next byte right %.1f%%\n", name[i], z / n, 100.0 * w / n);
    }
    std::printf("byte groups found:\n");
    for (int r = 0; r < 16; ++r) {
        std::string g; for (int x = 33; x < 127; ++x) if (role[x] == r) g += char(x);
        if (role[' '] == r) g += " (space)";
        if (role['\n'] == r) g += " (line end)";
        if (!g.empty()) std::printf("  %s\n", g.c_str());
    }
    std::printf("continuing \"The model \":\n%s\n", m[0].go_on("The model ", 300, 5).c_str());
    if (out) {
        Memory k; keep.store(k); k.save(out);
        std::ofstream f(std::string(out) + ".art", std::ios::binary);
        std::vector<Tree::Raw> P(72);
        parallel(48, [&](int i) { P[i] = keep.draw(i / 16, 100 + i); });
        parallel(12, [&](int i) { P[48 + i] = b[i].v; P[60 + i] = keep.draw(b[i].name, 7 + i, &b[i].v, &half); });
        for (auto& p : P) f.write(reinterpret_cast<const char*>(p.data()), p.size());
    }
}

int main(int c, char** v) try {
    std::string op = c > 2 ? v[1] : "";
    if (c>=2 && std::string(v[1])=="world") return world::command(c-1,v+1);
    if (op == "context") return ctx::command(c-1,v+1);
    if (op == "train") {
        Memory m;
        Pend::teach(m, c > 3 ? std::atoi(v[3]) : 60000, 40, 3);
        if (c > 4) { Pict f; f.teach(m, Pict::open(v[4]), 7, DIALS, KINDS); }
        if (c > 5) {
            auto s = Nav::open(v[5]);
            auto pool = Nav::pools(s, 41);
            m.add(Nav::fit(s, pool, 1, 7));  // no link: photos have not earned one yet
            m.add(Nav::returns(s, pool, 7));
            m.facts["navigation starts"] = std::count_if(pool.begin(), pool.end(), [](int q) { return q < 2; });
        }
        if (c > 6) Chess::teach(m, std::atoi(v[6]), 7);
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
    else if (op == "chess") chess(Memory::load(v[2]), c > 3 ? std::atoi(v[3]) : 400);
    else if (op == "scramble" && c > 3) {
        Memory m = Memory::load(v[2]);
        auto own = Chess::games(&m[Chess::WIN], 1, 40000, 424242, 10);
        m[Chess::WIN] = Chess::outcomes(own, 5, true);
        m.save(v[3]);
    }
    else if (op == "look" && c > 3) look(Memory::load(v[2]), std::atoi(v[3]), std::vector<std::string>(v + 4, v + c));
    else if (op == "serve" && c > 3) serve(Memory::load(v[2]), std::atoi(v[3]));
    else if (op == "ahead" && c > 3) ahead(Memory::load(v[2]), v[3]);
    else if (op == "transfer" && c > 3) transfer(v[2], v[3], c > 4 && std::string(v[4]) == "open");
    else if (op == "broken" && c > 3) broken(v[2], v[3]);
    else if (op == "parts" && c > 5) parts(v[2], v[3], v[4], v[5], c > 6 ? v[6] : nullptr);
    else { std::fprintf(stderr, "v1 world|context|train|watch|check|name|draw|swap|speed|chess|scramble|look|serve|ahead|transfer|broken|parts FILE ...\n"); return 2; }
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
