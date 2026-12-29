// Chess, through the same laws. The rules are supplied. What anything is worth
// is not. The model plays itself, starting from random moves, and learns two
// forecasts: who will go on to win from here, and which move will be played.
// It chooses by looking a little ahead and reading its own first forecast.
#pragma once
#include <array>
#include "pend.h"

namespace v1 {
struct Board {
    int8_t b[64] = {};       // positive for White; 1 pawn, knight, bishop, rook, queen, 6 king
    int turn = 1, king[2] = {4, 60}, rights = 15, ep = -1, half = 0;
    uint64_t key = 0;
};
struct Rules {
    std::vector<int> ray[64][8], jump[64], step[64];
    uint64_t z[13][64], zt, zr[16], ze[65];
    Rules() {
        const int d[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
        const int h[8][2] = {{1,2},{2,1},{-1,2},{-2,1},{1,-2},{2,-1},{-1,-2},{-2,-1}};
        auto in = [](int x, int y) { return x >= 0 && x < 8 && y >= 0 && y < 8; };
        for (int i = 0; i < 64; ++i) for (int k = 0; k < 8; ++k) {
            int x = i % 8, y = i / 8;
            for (int n = 1; in(x + n*d[k][0], y + n*d[k][1]); ++n) ray[i][k].push_back(x + n*d[k][0] + 8*(y + n*d[k][1]));
            if (!ray[i][k].empty()) step[i].push_back(ray[i][k][0]);
            if (in(x + h[k][0], y + h[k][1])) jump[i].push_back(x + h[k][0] + 8*(y + h[k][1]));
        }
        Rng g(20261229);
        for (auto& a : z) for (auto& q : a) q = g.next();
        zt = g.next();
        for (auto& q : zr) q = g.next();
        for (auto& q : ze) q = g.next();
    }
    static const Rules& get() { static const Rules r; return r; }
    uint64_t key(const Board& p) const {
        uint64_t k = zr[p.rights] ^ ze[p.ep + 1] ^ (p.turn < 0 ? zt : 0);
        for (int i = 0; i < 64; ++i) if (p.b[i]) k ^= z[p.b[i] + 6][i];
        return k;
    }
    Board start() const {
        Board p;
        const int r[8] = {4, 2, 3, 5, 6, 3, 2, 4};
        for (int i = 0; i < 8; ++i) { p.b[i] = r[i]; p.b[8+i] = 1; p.b[48+i] = -1; p.b[56+i] = -r[i]; }
        p.key = key(p);
        return p;
    }
    bool hit(const Board& p, int i, int s) const {  // does side s attack square i
        int q = i - 8*s;
        if (q >= 0 && q < 64 && ((i % 8 > 0 && p.b[q-1] == s) || (i % 8 < 7 && p.b[q+1] == s))) return true;
        for (int j : jump[i]) if (p.b[j] == 2*s) return true;
        for (int k = 0; k < 8; ++k) for (size_t n = 0; n < ray[i][k].size(); ++n)
            if (int v = p.b[ray[i][k][n]] * s) { if (v == 5 || v == (k < 4 ? 4 : 3) || (v == 6 && !n)) return true; break; }
        return false;
    }
    bool check(const Board& p) const { return hit(p, p.king[p.turn < 0], -p.turn); }
    Board play(const Board& p, int m) const {
        Board q = p;
        int i = m & 63, j = m >> 6 & 63, t = m >> 12, s = p.turn, src = p.b[i], dst = p.b[j];
        auto put = [&](int c, int v) { if (q.b[c]) q.key ^= z[q.b[c]+6][c]; q.b[c] = int8_t(v); if (v) q.key ^= z[v+6][c]; };
        q.key ^= zr[p.rights] ^ ze[p.ep+1];
        put(i, 0);
        put(j, t ? t*s : src);
        q.ep = -1;
        if (src == 6*s) {
            q.king[s < 0] = j;
            q.rights &= s > 0 ? 12 : 3;
            if (std::abs(i - j) == 2) { put(j > i ? i+3 : i-4, 0); put((i+j)/2, 4*s); }
        } else if (src == s) {
            if (j == p.ep) put(j - 8*s, 0);
            if (std::abs(i - j) == 16) q.ep = (i + j) / 2;
        }
        for (auto [c, keep] : {std::pair{7, 14}, {0, 13}, {63, 11}, {56, 7}}) if (i == c || j == c) q.rights &= keep;
        q.turn = -s;
        q.half = src == s || dst ? 0 : p.half + 1;
        q.key ^= zt ^ zr[q.rights] ^ ze[q.ep+1];
        return q;
    }
    // Every legal move with the board it leads to. loud: captures and promotions only.
    void moves(const Board& p, std::vector<std::pair<int,Board>>& out, bool loud = false) const {
        out.clear();
        int s = p.turn;
        auto add = [&](int i, int j, int t = 0) {
            if (p.b[i] == 6*s && std::abs(i - j) == 2 && (check(p) || hit(p, (i+j)/2, -s))) return;
            int m = i + 64*j + 4096*t;
            Board q = play(p, m);
            if (!hit(q, q.king[s < 0], -s)) out.push_back({m, q});
        };
        auto pawn = [&](int i, int j) { if (j >= 8 && j < 56) add(i, j); else for (int t = 5; t > 1; --t) add(i, j, t); };
        for (int i = 0; i < 64; ++i) {
            int t = p.b[i] * s;
            if (t <= 0) continue;
            if (t == 1) {
                int one = i + 8*s;
                if (!p.b[one] && (!loud || one < 8 || one >= 56)) pawn(i, one);
                if (!loud && !p.b[one] && i/8 == (s > 0 ? 1 : 6) && !p.b[one + 8*s]) add(i, one + 8*s);
                for (int j : {one - 1, one + 1})
                    if (j >= 0 && j < 64 && std::abs(j%8 - i%8) == 1 && (p.b[j]*s < 0 || (j == p.ep && !p.b[j]))) pawn(i, j);
            } else if (t == 2 || t == 6) {
                for (int j : t == 2 ? jump[i] : step[i]) if (p.b[j]*s < 0 || (!loud && !p.b[j])) add(i, j);
                if (!loud && t == 6 && i == (s > 0 ? 4 : 60)) {
                    int c = s > 0 ? p.rights : p.rights >> 2;
                    if (c & 1 && !p.b[i+1] && !p.b[i+2] && p.b[i+3] == 4*s) add(i, i+2);
                    if (c & 2 && !p.b[i-1] && !p.b[i-2] && !p.b[i-3] && p.b[i-4] == 4*s) add(i, i-2);
                }
            } else for (int k = t == 3 ? 4 : 0; k < (t == 4 ? 4 : 8); ++k)
                for (int j : ray[i][k]) { if (p.b[j]*s < 0 || (!loud && !p.b[j])) add(i, j); if (p.b[j]) break; }
        }
    }
    bool bare(const Board& p) const {
        int minor = 0;
        for (int v : p.b) { int t = std::abs(v); if (t == 1 || t == 4 || t == 5) return false; minor += t == 2 || t == 3; }
        return minor < 2;
    }
    static std::string text(int m) {
        std::string s;
        for (int q : {m & 63, m >> 6 & 63}) { s += char('a' + q % 8); s += char('1' + q / 8); }
        if (m >> 12) s += " pnbrqk"[m >> 12];
        return s;
    }
};

struct Chess {
    // What can be measured on a board, seen by the side to move. No worths.
    static std::vector<std::string> fields() {
        const char* kind[5] = {"pawns", "knights", "bishops", "rooks", "queens"};
        std::vector<std::string> f;
        for (int k = 0; k < 5; ++k) f.push_back(std::string(kind[k]) + ", mine less theirs");
        for (auto who : {"my ", "their "}) {
            for (auto k : kind) f.push_back(who + std::string(k));
            for (auto k : kind) f.push_back(who + std::string(k) + " attacked and unguarded");
            for (auto w : {"pieces attacked by pawns", "squares reached", "attacks near the other king", "pawns by the king",
                           "furthest pawn", "free pawns", "center pawns", "king file", "king rank"}) f.push_back(who + std::string(w));
        }
        for (auto w : {"pieces on the board", "in check", "quiet moves so far", "reach, mine less theirs", "king attack, mine less theirs", "castling"}) f.push_back(w);
        return f;
    }
    static constexpr int F = 5 + 2 * 19 + 6;
    static void look(const Rules& r, const Board& p, Sym* x) {
        int hits[2][64] = {}, pawnhit[2][64] = {}, reach[2] = {}, near[2] = {}, n[2][7] = {}, loose[2][7] = {}, kicked[2] = {};
        int cover[2] = {}, far[2] = {}, free_[2] = {}, mid[2] = {}, all = 0, me = p.turn;
        for (int i = 0; i < 64; ++i) {
            int v = p.b[i];
            if (!v) continue;
            int s = v > 0 ? 1 : -1, w = s != me, t = std::abs(v), ek = p.king[s > 0];
            ++n[w][t];
            ++all;
            auto touch = [&](int j) {
                ++hits[w][j];
                if (t > 1 && t < 6) { reach[w] += p.b[j]*s <= 0; near[w] += std::max(std::abs(j%8 - ek%8), std::abs(j/8 - ek/8)) < 2; }
            };
            if (t == 1) {
                int one = i + 8*s, y = s > 0 ? i/8 : 7 - i/8;
                for (int j : {one - 1, one + 1}) if (j >= 0 && j < 64 && std::abs(j%8 - i%8) == 1) { touch(j); ++pawnhit[w][j]; }
                bool open = true;
                for (int q = one; q >= 0 && q < 64 && open; q += 8*s)
                    for (int d = -1; d < 2; ++d) if (i%8 + d >= 0 && i%8 + d < 8 && p.b[q+d] == -s) open = false;
                free_[w] += open;
                far[w] = std::max(far[w], y + (open ? 8 : 0));
                mid[w] += i%8 > 2 && i%8 < 5 && y > 2;
                int k = p.king[s < 0];
                cover[w] += std::abs(i%8 - k%8) < 2 && (i/8 - k/8) * s > 0 && (i/8 - k/8) * s < 3;
            } else if (t == 2 || t == 6) { for (int j : t == 2 ? r.jump[i] : r.step[i]) touch(j); }
            else for (int k = t == 3 ? 4 : 0; k < (t == 4 ? 4 : 8); ++k) for (int j : r.ray[i][k]) { touch(j); if (p.b[j]) break; }
        }
        for (int i = 0; i < 64; ++i) if (p.b[i]) {
            int w = (p.b[i] > 0 ? 1 : -1) != me, t = std::abs(p.b[i]);
            if (t < 6 && hits[!w][i] && !hits[w][i]) ++loose[w][t];
            if (t > 1 && pawnhit[!w][i]) ++kicked[w];
        }
        int i = 0;
        for (int t = 1; t < 6; ++t) x[i++] = Sym(128 + n[0][t] - n[1][t]);
        for (int w = 0; w < 2; ++w) {
            for (int t = 1; t < 6; ++t) x[i++] = Sym(n[w][t]);
            for (int t = 1; t < 6; ++t) x[i++] = Sym(loose[w][t]);
            int s = w ? -me : me, k = p.king[s < 0];
            for (int v : {kicked[w], reach[w], near[w], cover[w], far[w], free_[w], mid[w], k % 8, s > 0 ? k/8 : 7 - k/8}) x[i++] = Sym(std::min(255, v));
        }
        for (int v : {all, int(r.check(p)), std::min(p.half, 100), 128 + (reach[0] - reach[1]) / 2, 128 + near[0] - near[1], me > 0 ? p.rights : (p.rights >> 2 | (p.rights & 3) << 2)}) x[i++] = Sym(v);
    }
    // One candidate move, before it is played.
    static std::vector<std::string> choices() {
        return {"piece", "takes", "becomes", "gives check", "to a square they attack", "to a square a pawn attacks", "to a guarded square",
                "leaves an attacked square", "leaves a guarded square", "rank reached", "file reached", "rank left", "file left",
                "pieces on the board", "takes back", "legal moves", "castles", "in check"};
    }
    static constexpr int CF = 18;
    static void choice(const Rules& r, const Board& p, int m, const Board& q, int last, int menu, Sym* x) {
        int i = m & 63, j = m >> 6 & 63, s = p.turn, t = std::abs(p.b[i]), all = 0;
        auto pawn = [&](int c, int side) { int o = c - 8*side; return o >= 0 && o < 64 && ((c%8 > 0 && p.b[o-1] == side) || (c%8 < 7 && p.b[o+1] == side)); };
        auto rank = [&](int c) { return s > 0 ? c/8 : 7 - c/8; };
        for (int v : p.b) all += v != 0;
        bool guard = false;
        {   // someone other than the mover protects the arrival square
            Board w = q;
            w.b[j] = int8_t(-s);
            guard = r.hit(w, j, s);
        }
        int k = 0;
        for (int v : {t, t == 1 && j == p.ep ? 1 : std::abs(p.b[j]), m >> 12, int(r.check(q)), int(r.hit(q, j, -s)), int(pawn(j, -s)), int(guard),
                      int(r.hit(p, i, -s)), int(r.hit(p, i, s)), rank(j), j % 8, rank(i), i % 8, all, int(last >= 0 && j == (last >> 6 & 63) && p.b[j]), std::min(menu, 255),
                      int(t == 6 && std::abs(i - j) == 2), int(r.check(p))}) x[k++] = Sym(v);
    }
    static constexpr const char *WIN = "chess, who wins", *PLAYED = "chess, move played";

    struct Player {
        const Rules& r = Rules::get();
        const Law* win = nullptr;    // none: plays at random
        int depth = 1;
        i64 looked = 0;
        std::vector<uint64_t> seen;  // boards already on this game's path
        static constexpr int SURE = 1 << 26;
        int judge(const Board& p) {
            ++looked;
            Sym x[F + 4];
            look(r, p, x);
            const int32_t* q = win->ask(x);
            return q[2] - q[0];      // expected result for the side to move
        }
        int calm(const Board& p, int lo, int hi, int d) {  // play out captures first
            int best = -SURE;
            bool in = r.check(p);
            if (!in || d >= 6) { best = judge(p); if (best >= hi || d >= 6) return best; lo = std::max(lo, best); }
            std::vector<std::pair<int,Board>> a;
            r.moves(p, a, !in);
            if (a.empty()) return in ? -SURE + 64 : best;
            order(p, a);
            for (auto& [m, q] : a) { int v = -calm(q, -hi, -lo, d + 1); if (v > best) { best = v; lo = std::max(lo, v); if (lo >= hi) break; } }
            return best;
        }
        static void order(const Board& p, std::vector<std::pair<int,Board>>& a) {  // speed only
            std::stable_sort(a.begin(), a.end(), [&](auto& s, auto& t) { return std::abs(p.b[s.first >> 6 & 63]) + (s.first >> 12) > std::abs(p.b[t.first >> 6 & 63]) + (t.first >> 12); });
        }
        int ahead(const Board& p, int d, int lo, int hi, int ply, std::vector<int>* line = nullptr) {
            if (p.half >= 100 || r.bare(p) || std::find(seen.begin(), seen.end(), p.key) != seen.end()) return 0;
            if (d <= 0) return calm(p, lo, hi, 0);
            std::vector<std::pair<int,Board>> a;
            r.moves(p, a);
            if (a.empty()) return r.check(p) ? -SURE + ply : 0;
            order(p, a);
            seen.push_back(p.key);
            int best = -2 * SURE;
            std::vector<int> sub;
            for (auto& [m, q] : a) {
                int v = -ahead(q, d - 1, -hi, -lo, ply + 1, line ? &sub : nullptr);
                if (v > best) {
                    best = v;
                    if (line) { *line = {m}; line->insert(line->end(), sub.begin(), sub.end()); }
                    lo = std::max(lo, v);
                    if (lo >= hi) break;
                }
            }
            seen.pop_back();
            return best;
        }
        struct Thought { int move = 0, value = 0; std::vector<int> line; };
        // Every legal move with its forecast, best first. Equal ones in random order.
        std::vector<Thought> think(const Board& p, Rng& g, bool full = false) {
            std::vector<std::pair<int,Board>> a;
            r.moves(p, a);
            for (size_t i = a.size(); i > 1; --i) std::swap(a[i-1], a[g.below(int(i))]);
            std::vector<Thought> out;
            if (!win) { for (auto& [m, q] : a) out.push_back({m, 0, {m}}); return out; }
            order(p, a);
            seen.push_back(p.key);
            int best = -2 * SURE;
            for (auto& [m, q] : a) {
                Thought t{m, 0, {}};
                t.value = -ahead(q, depth - 1, -2 * SURE, full ? 2 * SURE : -best, 1, &t.line);
                t.line.insert(t.line.begin(), m);
                best = std::max(best, t.value);
                out.push_back(std::move(t));
            }
            seen.pop_back();
            std::stable_sort(out.begin(), out.end(), [](auto& s, auto& t) { return s.value > t.value; });
            return out;
        }
    };
    struct Game { int result = 0; std::vector<int> moves; std::vector<char> chosen; int opening = 0; };
    // wild: one move in this many is random, so practice keeps meeting new boards.
    static Game game(Player a, Player b, uint64_t seed, int opening, int wild = 0) {
        const Rules& r = Rules::get();
        Rng g(seed);
        Game o;
        o.opening = opening;
        Board p = r.start();
        std::vector<uint64_t> past;
        std::vector<std::pair<int,Board>> l;
        for (int ply = 0; ply < 200; ++ply) {
            r.moves(p, l);
            if (l.empty()) { o.result = r.check(p) ? -p.turn : 0; return o; }
            if (p.half >= 100 || r.bare(p) || std::count(past.begin(), past.end(), p.key) >= 2) return o;
            int m;
            bool free = ply < opening || (wild && !g.below(wild));
            if (free) m = l[g.below(int(l.size()))].first;
            else {
                Player& who = p.turn > 0 ? a : b;
                who.seen.assign(past.begin(), past.end());
                m = who.think(p, g)[0].move;
            }
            past.push_back(p.key);
            o.moves.push_back(m);
            o.chosen.push_back(!free);
            p = r.play(p, m);
        }
        return o;
    }
    static std::vector<Game> games(const Law* win, int depth, int n, uint64_t seed, int wild) {
        std::vector<Game> out(n);
        parallel(n, [&](int i) {
            Player a;
            a.win = win;
            a.depth = depth;
            uint64_t s = mix(seed, i);
            out[i] = game(a, a, s, win ? 4 + int(s % 12) : 400, wild);
        });
        return out;
    }
    // broken: hand each game the result of another one.
    static Law outcomes(const std::vector<Game>& all, uint64_t seed, bool broken = false) {
        const Rules& r = Rules::get();
        std::vector<int> result;
        for (auto& g : all) result.push_back(g.result);
        if (broken) { Rng g(seed + 1); for (size_t i = result.size(); i > 1; --i) std::swap(result[i-1], result[g.below(int(i))]); }
        std::vector<Sheet> part(64);
        parallel(64, [&](int w) {
            part[w].F = F;
            Sym x[F + 4];
            for (size_t e = w; e < all.size(); e += 64) {
                Rng g(mix(seed, e));
                Board p = r.start();
                for (size_t t = 0; t < all[e].moves.size(); ++t) {
                    if (int(t) >= std::min(all[e].opening, 20) && !g.below(4)) { look(r, p, x); part[w].add(x, 1 + result[e] * p.turn, uint32_t(e)); }
                    p = r.play(p, all[e].moves[t]);
                }
            }
        });
        Sheet s;
        s.F = F;
        for (auto& q : part) { s.x.insert(s.x.end(), q.x.begin(), q.x.end()); s.y.insert(s.y.end(), q.y.begin(), q.y.end()); s.ep.insert(s.ep.end(), q.ep.begin(), q.ep.end()); }
        Law l(WIN, 3, fields());
        Growth g;
        g.pairs = 12;
        l.grow(s, seed, g);
        return l;
    }
    // Which move will be played, learned from moves the model chose itself.
    static Law replies(const std::vector<Game>& all, uint64_t seed) {
        const Rules& r = Rules::get();
        std::vector<Sheet> part(64);
        parallel(64, [&](int w) {
            part[w].F = CF;
            Sym x[CF + 4];
            std::vector<std::pair<int,Board>> a;
            for (size_t e = w; e < all.size(); e += 64) {
                Rng g(mix(seed, e));
                Board p = r.start();
                for (size_t t = 0; t < all[e].moves.size(); ++t) {
                    if (all[e].chosen[t] && !g.below(30)) {
                        r.moves(p, a);
                        for (auto& [m, q] : a) { choice(r, p, m, q, t ? all[e].moves[t-1] : -1, int(a.size()), x); part[w].add(x, m == all[e].moves[t], uint32_t(e)); }
                    }
                    p = r.play(p, all[e].moves[t]);
                }
            }
        });
        Sheet s;
        s.F = CF;
        for (auto& q : part) { s.x.insert(s.x.end(), q.x.begin(), q.x.end()); s.y.insert(s.y.end(), q.y.begin(), q.y.end()); s.ep.insert(s.ep.end(), q.ep.begin(), q.ep.end()); }
        Law l(PLAYED, 2, choices());
        Growth g;
        g.pairs = 12;
        l.grow(s, seed, g);
        return l;
    }
    // Every legal reply with its share of belief, likeliest first.
    static std::vector<std::pair<i64,int>> expect(const Law& l, const Board& p, int last) {
        const Rules& r = Rules::get();
        std::vector<std::pair<int,Board>> a;
        r.moves(p, a);
        std::vector<std::pair<i64,int>> out;
        i64 t = 0;
        Sym x[CF + 4];
        for (auto& [m, q] : a) { choice(r, p, m, q, last, int(a.size()), x); out.push_back({l.ask(x)[1], m}); t += out.back().first; }
        for (auto& o : out) o.first = o.first * UNIT / std::max<i64>(1, t);
        std::sort(out.begin(), out.end(), [](auto& s, auto& t) { return s.first != t.first ? s.first > t.first : s.second < t.second; });
        return out;
    }
    // Random games first, then rounds of play against itself.
    static void teach(Memory& m, int games_, uint64_t seed) {
        Law win = outcomes(games(nullptr, 1, games_ * 3, seed, 0), seed);
        std::vector<Game> keep;
        for (int round = 1; round < 4; ++round) {
            auto z = games(&win, 1, games_, mix(seed, round), 10);
            keep.insert(keep.end(), z.begin(), z.end());
            win = outcomes(keep, mix(seed, 10 + round));
        }
        m.add(replies(games(&win, 1, games_, mix(seed, 4), 10), seed));
        m.add(std::move(win));
        m.facts["chess games"] = i64(games_) * 7;
    }
    struct Tally { int win = 0, draw = 0, loss = 0; int n() const { return win + draw + loss; } double score() const { return (win + draw * 0.5) / n(); } };
    static Tally match(const Law* a, int da, const Law* b, int db, int n, uint64_t seed) {
        std::vector<int> r(n);
        parallel(n, [&](int i) {
            Player x, y;
            x.win = a; x.depth = da; y.win = b; y.depth = db;
            uint64_t s = mix(seed, i / 2);
            r[i] = i % 2 ? -game(y, x, s, 6 + int(s % 4)).result : game(x, y, s, 6 + int(s % 4)).result;
        });
        Tally t;
        for (int q : r) (q > 0 ? t.win : q < 0 ? t.loss : t.draw)++;
        return t;
    }
};
}  // namespace v1
