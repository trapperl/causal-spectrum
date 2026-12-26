// Connect Four: 7 columns of 6. Squares are column*6+row. Rules and an exact
// solver, both outside the learner.
#pragma once
#ifdef ROUND2
#include "learner2.h"
#else
#include "learner.h"
#endif
struct Connect4 {
    static constexpr int CELLS = 42, MOVES = 7;
    static u64 wide(u64 b) { u64 r = 0; for (int c = 0; c < 7; c++) r |= (b >> (6 * c) & 63) << (7 * c); return r; }
    u64 me = 0, all = 0; int ply = 0; // 7 bits per column inside, side to move owns `me`
    static constexpr u64 BOTTOM = 0x40810204081ull, FULLB = BOTTOM * 63;
    static bool four(u64 b) { for (int d : {1, 7, 6, 8}) { u64 m = b & b >> d; if (m & m >> 2 * d) return true; } return false; }
    bool can(int c) const { return !(all >> (7 * c + 5) & 1); }
    bool play(int c) { // true if the mover just won
        u64 mv = (all + (1ull << 7 * c)) & (63ull << 7 * c);
        u64 mine = me | mv; me = all ^ me; all |= mv; ply++;
        return four(mine);
    }
    bool wins(int c) const { return four(me | ((all + (1ull << 7 * c)) & (63ull << 7 * c))); }
    static u64 pack(u64 b) { u64 r = 0; for (int c = 0; c < 7; c++) r |= (b >> (7 * c) & 63) << (6 * c); return r; }
    Board seen() const { return {pack(all ^ me), pack(me)}; } // after a move, from the mover's side
};
// Win/draw/loss for the side to move: 1, 0, -1.
struct Solver4 {
    std::vector<u64> key; std::vector<int8_t> val; u64 mask; u64 nodes = 0;
    Solver4(int bits = 20) : key(1ull << bits), val(1ull << bits), mask((1ull << bits) - 1) {}
    int solve(const Connect4 &g, int a = -1, int b = 1) {
        nodes++;
        if (g.ply == 42) return 0;
        for (int c = 0; c < 7; c++) if (g.can(c) && g.wins(c)) return 1;
        if (g.ply == 41) return 0;
        u64 k = g.me + g.all + Connect4::BOTTOM, s = mix(k) & mask;
        if (key[s] == k) { // stored as bound: value*4 + kind
            int v = (val[s] >> 2), kind = val[s] & 3;
            if (kind == 0) return v;
            if (kind == 1) a = std::max(a, v); else b = std::min(b, v);
            if (a >= b) return v;
        }
        int a0 = a, best = -1;
        // A move that lets the reply win at once loses, so only block when forced.
        Connect4 o = g; o.me = g.all ^ g.me; int forced = -1, threats = 0;
        for (int c = 0; c < 7; c++) if (o.can(c) && o.wins(c)) forced = c, threats++;
        if (threats > 1) return -1;
        static const int order[7] = {3, 2, 4, 1, 5, 0, 6};
        for (int c : order) if (g.can(c) && (forced < 0 || c == forced)) {
            Connect4 n = g; n.play(c);
            int v = -solve(n, -b, -a);
            best = std::max(best, v); a = std::max(a, v);
            if (a >= b) break;
        }
        key[s] = k; val[s] = int8_t(best * 4 + (best <= a0 ? 2 : best >= b ? 1 : 0));
        return best;
    }
};
