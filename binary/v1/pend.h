// The pendulum, seen through the shared model. Fields in, forecasts out.
// The model is never told an equation, an angle, or the motor strength.
#pragma once
#include <atomic>
#include <functional>
#include <thread>
#include "memory.h"
#include "rig.h"

namespace v1 {
inline void parallel(int n, const std::function<void(int)>& f) {
    std::atomic<int> at{0};
    std::vector<std::thread> t;
    int w = std::min<int>(n, std::max(1u, std::thread::hardware_concurrency()));
    for (int k = 0; k < w; ++k) t.emplace_back([&] { int i; while ((i = at++) < n) f(i); });
    for (auto& x : t) x.join();
}

struct Pend {
    static constexpr int STEP = 49, EAR = 16, GOAL = 128, ACTS = 5, MODES = 2;
    static constexpr int MOVE = 14;  // fields of the motion law before the chain
    using Spots = std::array<int,4>;  // x and y of each light, quarter pixels
    struct Seen { Spots at; std::array<Sym,4> ears; int goal; };
    struct Path { Spots old, last, now; };

    static std::vector<std::string> fields(int chain) {
        std::vector<std::string> f;
        const char* c[4] = {"light 1 across", "light 1 down", "light 2 across", "light 2 down"};
        for (auto s : c) f.push_back(s);
        for (auto s : c) f.push_back(std::string(s) + ", last move");
        for (auto s : c) f.push_back(std::string(s) + ", move before");
        f.push_back("pulse");
        f.push_back("hidden kind");
        for (int i = 0; i < chain; ++i) f.push_back(std::string(c[i]) + ", next change");
        return f;
    }
    static int byte(int v) { return std::max(0, std::min(255, v)); }
    static void context(const Path& p, int act, int mode, Sym* x) {
        for (int i = 0; i < 4; ++i) {
            x[i] = Sym(p.now[i]);
            x[4+i] = Sym(byte(128 + 2 * (p.now[i] - p.last[i])));
            x[8+i] = Sym(byte(128 + 2 * (p.last[i] - p.old[i])));
        }
        x[12] = Sym(act);
        x[13] = Sym(mode);
    }
    static int change(const Path& p, const Spots& n, int i) {
        int d = (n[i] - p.now[i]) - (p.now[i] - p.last[i]) + STEP / 2;
        return std::max(0, std::min(STEP - 1, d));
    }
    static Path moved(const Path& p, const Spots& n) { return {p.last, p.now, n}; }

    static Seen look(Rig& r, Rng& g) {
        Seen s;
        static thread_local uint8_t img[Rig::SIDE * Rig::SIDE];
        for (int j = 0; j < 2; ++j) {
            r.camera(j, img);
            auto a = spot(img);
            s.at[2*j] = a[0];
            s.at[2*j+1] = a[1];
        }
        int8_t l[64], m[64];
        r.sound(l, m, g);
        auto a = ear(l), b = ear(m);
        s.ears = {a[0], a[1], b[0], b[1]};
        s.goal = std::min(GOAL - 1, std::max(0, int(GOAL - 21 * r.off())));
        return s;
    }
    static void place(Rig& r, Rng& g, bool up) {
        auto u = [&](double s) { return s * (g.below(2001) - 1000) / 1000.0; };
        r = Rig();
        r.a1 = (up ? M_PI : 0) + u(up ? 0.35 : M_PI);
        r.a2 = (up ? M_PI : 0) + u(up ? 0.35 : M_PI);
        r.w1 = u(up ? 0.5 : 2);
        r.w2 = u(up ? 0.5 : 2);
    }

    // ---- learning ------------------------------------------------------
    struct Data { Sheet move[4], ears[4], goal; std::vector<Sym> truth; };
    static constexpr double WEAK = 0.4;
    static Data practice(int episodes, int len, uint64_t seed, uint32_t base) {
        int T = 32;
        std::vector<Data> part(T);
        parallel(T, [&](int w) {
            Data& d = part[w];
            for (int i = 0; i < 4; ++i) { d.move[i].F = MOVE + i; d.ears[i].F = 12 + i; }
            d.goal.F = 4;
            for (int e = w; e < episodes; e += T) {
                Rng g(mix(seed, e));
                Rig r;
                place(r, g, e % 4 != 0);
                bool weak = g.below(2);
                r.strength = weak ? WEAK : 1;
                d.truth.push_back(weak);  // for grading only, never a field
                Path p;
                int act = 0;
                p.old = look(r, g).at; r.push(0);
                p.last = look(r, g).at; r.push(0);
                p.now = look(r, g).at;
                for (int t = 0; t < len; ++t) {
                    if (g.below(5) < 3) act = g.below(ACTS);
                    Sym x[24];
                    context(p, act, 0, x);
                    r.push(act);
                    Seen n = look(r, g);
                    for (int i = 0; i < 4; ++i) {
                        int c = change(p, n.at, i);
                        d.move[i].add(x, c, base + e);
                        x[MOVE + i] = Sym(c);
                    }
                    p = moved(p, n.at);
                    context(p, 0, 0, x);
                    for (int i = 0; i < 4; ++i) {
                        d.ears[i].add(x, n.ears[i], base + e);
                        x[12 + i] = n.ears[i];
                    }
                    Sym y[4];
                    for (int i = 0; i < 4; ++i) y[i] = Sym(n.at[i]);
                    d.goal.add(y, n.goal, base + e);
                }
            }
        });
        Data all = std::move(part[0]);
        auto join = [](Sheet& a, const Sheet& b) {
            a.x.insert(a.x.end(), b.x.begin(), b.x.end());
            a.y.insert(a.y.end(), b.y.begin(), b.y.end());
            a.ep.insert(a.ep.end(), b.ep.begin(), b.ep.end());
        };
        // truth is listed per worker, in episode order within the worker
        std::vector<Sym> truth(episodes);
        for (int w = 0; w < T; ++w) {
            auto& t = w ? part[w].truth : all.truth;
            for (size_t k = 0; k < t.size(); ++k) truth[w + k * T] = t[k];
        }
        for (int w = 1; w < T; ++w) {
            for (int i = 0; i < 4; ++i) { join(all.move[i], part[w].move[i]); join(all.ears[i], part[w].ears[i]); }
            join(all.goal, part[w].goal);
        }
        all.truth = truth;
        return all;
    }
    // ---- hidden kinds ---------------------------------------------------
    // Two recordings are alike when the same situations lead to the same
    // outcomes in both. Rows are episodes, contexts are (situation, outcome),
    // and one pass of the shared-context operator lets episodes that agree
    // pull each other's score together. What an ordinary forecast already
    // explains is subtracted, so only the unexplained agreement counts. The
    // sign of the settled score splits the episodes in two.
    static std::vector<Sym> split(const Law* l, const Sheet* s, int laws, uint32_t base,
                                  int episodes, uint64_t seed, int rounds = 40) {
        std::vector<std::vector<int>> at(laws);
        parallel(laws, [&](int i) {
            at[i].resize(s[i].size());
            for (size_t r = 0; r < s[i].size(); ++r) at[i][r] = l[i].leaf(&s[i].x[r * s[i].F]);
        });
        Rng g(seed);
        std::vector<i64> v(episodes);
        for (auto& x : v) x = g.below(2) ? 1 << 20 : -(1 << 20);
        for (int round = 0; round < rounds; ++round) {
            std::vector<std::vector<i64>> gain(laws, std::vector<i64>(episodes));
            parallel(laws, [&](int i) {
                int K = l[i].K;
                std::vector<i64> z(l[i].n.size()), w(l[i].nodes.size());
                for (size_t r = 0; r < s[i].size(); ++r) {
                    z[size_t(at[i][r]) * K + s[i].y[r]] += v[s[i].ep[r] - base];
                    w[at[i][r]] += v[s[i].ep[r] - base];
                }
                for (size_t r = 0; r < s[i].size(); ++r) {
                    size_t c = size_t(at[i][r]) * K + s[i].y[r];
                    i64 mine = v[s[i].ep[r] - base];  // never count its own vote
                    i64 n = l[i].n[c], N = l[i].support(at[i][r]);
                    if (n > 1) gain[i][s[i].ep[r] - base] +=
                        (z[c] - mine) / (n + PRIOR) - (w[at[i][r]] - mine) / (N + PRIOR);
                }
            });
            i64 mean = 0, top = 1;
            for (int e = 0; e < episodes; ++e) {
                v[e] = 0;
                for (auto& q : gain) v[e] += q[e];
                mean += v[e];
            }
            mean /= episodes;
            for (auto& x : v) { x -= mean; top = std::max(top, x < 0 ? -x : x); }
            for (auto& x : v) x = i64(i128(x) * (i64(1) << 24) / top);
        }
        std::vector<Sym> kind(episodes);
        for (int e = 0; e < episodes; ++e) kind[e] = v[e] > 0;
        return kind;
    }
    // Bits each episode costs under each hidden kind, for a set of laws that
    // read the kind from one field. This is how a kind is discovered: an
    // episode belongs to whichever kind explains it in the fewest bits.
    static std::vector<std::vector<i64>> weigh(const Law* l, const Sheet* s, int laws, int field,
                                               int kinds, uint32_t base, int episodes) {
        std::vector<std::vector<i64>> c(kinds, std::vector<i64>(episodes));
        parallel(kinds, [&](int k) {
            std::vector<Sym> x;
            for (int i = 0; i < laws; ++i)
                for (size_t r = 0; r < s[i].size(); ++r) {
                    x.assign(&s[i].x[r * s[i].F], &s[i].x[r * s[i].F] + s[i].F);
                    x[field] = Sym(k);
                    c[k][s[i].ep[r] - base] += bits(l[i].ask(x.data())[s[i].y[r]]);
                }
        });
        return c;
    }
    static void stamp(Sheet* s, int laws, int field, uint32_t base, const std::vector<Sym>& kind) {
        for (int i = 0; i < laws; ++i)
            for (size_t r = 0; r < s[i].size(); ++r) s[i].x[r * s[i].F + field] = kind[s[i].ep[r] - base];
    }

    static void teach(Memory& m, int episodes, int len, uint64_t seed) {
        Data d = practice(episodes, len, seed, 0);
        Law move[4], ears[4], goal("goal reading", GOAL, {"light 1 across", "light 1 down", "light 2 across", "light 2 down"});
        const char* side[4] = {"left loudness", "left pitch", "right loudness", "right pitch"};
        std::vector<Sym> kind(episodes, 0);
        parallel(9, [&](int i) {
            if (i < 4) {
                move[i] = Law("motion " + std::to_string(i), STEP, fields(i));
                move[i].grow(d.move[i], seed);
            } else if (i < 8) {
                auto f = fields(0);
                f.resize(12);
                for (int k = 4; k < i; ++k) f.push_back(side[k-4]);
                ears[i-4] = Law(std::string("sound, ") + side[i-4], EAR, f);
                ears[i-4].grow(d.ears[i-4], seed);
            } else goal.grow(d.goal, seed);
        });
        kind = split(move, d.move, 4, 0, episodes, seed);
        for (int round = 0; round < 3; ++round) {
            stamp(d.move, 4, 13, 0, kind);
            parallel(4, [&](int i) { move[i].grow(d.move[i], seed + round); });
            if (round == 2) break;
            auto c = weigh(move, d.move, 4, 13, MODES, 0, episodes);
            for (int e = 0; e < episodes; ++e) kind[e] = c[1][e] < c[0][e];
        }
        int agree = 0;
        for (int e = 0; e < episodes; ++e) agree += kind[e] == d.truth[e];
        // Kinds have no names. This one only tells the viewer which to call strong.
        m.facts["viewer label, strong kind"] = agree * 2 >= episodes ? 0 : 1;
        m.facts["pendulum episodes"] = episodes;
        m.facts["pendulum observations"] = i64(d.goal.size());
        m.facts["hidden kind agrees with motor, per thousand"] = std::max(agree, episodes - agree) * 1000ll / episodes;
        for (auto& l : move) m.add(std::move(l));
        for (auto& l : ears) m.add(std::move(l));
        m.add(std::move(goal));
    }
};

// What the model believes right now: weighted histories, each with its own
// past motion and its own idea of which hidden kind of rig this is.
struct Mind {
    struct Guess { Pend::Path p; int kind; i64 w; };
    const Law* move[4];
    const Law* ears[4];
    const Law* goal;
    std::vector<i64> worth;  // expected goal reading per goal leaf, x1024
    std::vector<Guess> g;
    Rng rng;
    int swap[Pend::ACTS] = {0, 1, 2, 3, 4};  // what it thinks each pulse is
    i64 surprise = 0;  // bits the last real observation cost, 1/65536

    Mind(const Memory& m, uint64_t seed, int guesses = 256) : rng(seed) {
        for (int i = 0; i < 4; ++i) {
            move[i] = &m["motion " + std::to_string(i)];
            static const char* s[4] = {"left loudness", "left pitch", "right loudness", "right pitch"};
            ears[i] = &m[std::string("sound, ") + s[i]];
        }
        goal = &m["goal reading"];
        for (size_t i = 0; i < goal->nodes.size(); ++i) {
            i64 e = 0;
            for (int v = 0; v < goal->K; ++v) e += i64(goal->q[i * goal->K + v]) * v;
            worth.push_back(e >> 14);
        }
        g.resize(guesses);
    }
    void begin(const Pend::Path& p) {
        for (size_t i = 0; i < g.size(); ++i) g[i] = {p, int(i % Pend::MODES), 1};
    }
    i64 value(const Pend::Spots& s) const {
        Sym y[4];
        for (int i = 0; i < 4; ++i) y[i] = Sym(s[i]);
        return worth[goal->leaf(y)];
    }
    Pend::Spots imagine(const Pend::Path& p, int act, int kind, Rng& r) const {
        Sym x[24];
        Pend::context(p, swap[act], kind, x);
        Pend::Spots n;
        for (int i = 0; i < 4; ++i) {
            int c = move[i]->draw(x, r);
            x[Pend::MOVE + i] = Sym(c);
            n[i] = Pend::byte(2 * p.now[i] - p.last[i] + c - Pend::STEP / 2);
        }
        return n;
    }
    // A real event. Light and sound may each be missing. Missing is not zero.
    void see(int act, const Pend::Spots* light, const std::array<Sym,4>* heard) {
        std::vector<i64> cost(g.size());
        for (size_t k = 0; k < g.size(); ++k) {
            auto& a = g[k];
            if (rng.below(100) == 0) a.kind = rng.below(Pend::MODES);  // rigs can change
            Pend::Spots n;
            Sym x[24];
            if (light) {
                Pend::context(a.p, swap[act], a.kind, x);
                for (int i = 0; i < 4; ++i) {
                    int c = Pend::change(a.p, *light, i);
                    cost[k] += bits(move[i]->ask(x)[c]);
                    x[Pend::MOVE + i] = Sym(c);
                }
                n = *light;
            } else n = imagine(a.p, act, a.kind, rng);
            a.p = Pend::moved(a.p, n);
            if (heard && !light) {
                Pend::context(a.p, 0, 0, x);
                for (int i = 0; i < 4; ++i) {
                    cost[k] += bits(ears[i]->ask(x)[(*heard)[i]]);
                    x[12 + i] = (*heard)[i];
                }
            }
        }
        i64 least = *std::min_element(cost.begin(), cost.end());
        i64 sum = 0, before = 0;
        i128 square = 0;
        for (size_t k = 0; k < g.size(); ++k) {
            before += g[k].w;
            g[k].w = g[k].w * weight(cost[k] - least) >> 10;
            sum += g[k].w;
        }
        surprise = least + (sum ? lg(uint64_t(before)) + (20 << 16) - lg(uint64_t(sum)) : 0);
        for (auto& a : g) {  // rescale to about 2^20 shares each
            a.w = sum ? i64(i128(a.w) * (i64(g.size()) << 16) / sum) : 1;
            square += i128(a.w) * a.w;
        }
        i64 total = 0;
        for (auto& a : g) total += a.w;
        if (square * i128(g.size()) > i128(2) * total * total) {  // keep the likely, evenly spaced
            std::vector<Guess> next;
            i64 at = 0, step = total / i64(g.size()), u = rng.below(int(std::max<i64>(1, step)));
            size_t k = 0;
            for (size_t i = 0; i < g.size(); ++i, u += step) {
                while (k + 1 < g.size() && at + g[k].w <= u) at += g[k++].w;
                next.push_back(g[k]);
                next.back().w = 1 << 16;
            }
            g = next;
        }
    }
    int share(int kind) const {  // percent belief
        i64 a = 0, t = 0;
        for (auto& x : g) { t += x.w; if (x.kind == kind) a += x.w; }
        return int(a * 100 / std::max<i64>(1, t));
    }
    const Guess& any(Rng& r) const {
        i64 t = 0;
        for (auto& x : g) t += x.w;
        i64 u = i64(i128(r.next() >> 1) * t >> 63);
        for (auto& x : g) { if (u < x.w) return x; u -= x.w; }
        return g.back();
    }

    struct Future { int first = -1; i64 sum = 0; std::vector<int> acts; std::vector<Pend::Path> p; std::vector<int> kind;
                    std::vector<std::vector<Pend::Spots>> film; };
    struct Plan { std::vector<Future> best; int act = 0; };  // best[a] starts with action a
    // Look ahead under every first action. Each plan is judged on the same
    // sampled futures, and only its first action is ever carried out.
    Plan plan(int depth, int futures, int width, uint64_t seed, bool film = false) const {
        Future root;
        Rng r(seed);
        for (int k = 0; k < futures; ++k) { auto& a = any(r); root.p.push_back(a.p); root.kind.push_back(a.kind); }
        if (film) root.film.resize(futures);
        std::vector<Future> beam{root};
        for (int d = 0; d < depth; ++d) {
            std::vector<Future> next;
            for (auto& b : beam)
                for (int a = 0; a < Pend::ACTS; ++a) {
                    Future n = b;
                    if (!d) n.first = a;
                    n.acts.push_back(a);
                    for (int k = 0; k < futures; ++k) {
                        Rng luck(mix(seed, d * 1000 + k));
                        auto s = imagine(n.p[k], a, n.kind[k], luck);
                        n.p[k] = Pend::moved(n.p[k], s);
                        n.sum += value(s);
                        if (film) n.film[k].push_back(s);
                    }
                    next.push_back(std::move(n));
                }
            std::stable_sort(next.begin(), next.end(), [](const Future& a, const Future& b) { return a.sum > b.sum; });
            std::array<int, Pend::ACTS> got{};
            beam.clear();
            for (auto& n : next) if (got[n.first] < width) { ++got[n.first]; beam.push_back(std::move(n)); }
        }
        Plan out;
        out.best.resize(Pend::ACTS);
        for (auto& b : beam) if (out.best[b.first].first < 0) out.best[b.first] = b;
        for (int a = 1; a < Pend::ACTS; ++a)
            if (out.best[a].sum > out.best[out.act].sum) out.act = a;
        return out;
    }
};
}  // namespace v1
