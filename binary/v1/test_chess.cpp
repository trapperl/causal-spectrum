// The rules of chess against published move counts, and what the model may see.
#include <cstdio>
#include "chess.h"
using namespace v1;
static int failed = 0;
static void expect(bool ok, const char* what) { std::printf("%s  %s\n", ok ? "pass" : "FAIL", what); failed += !ok; }
static i64 count(const Board& p, int d) {
    if (!d) return 1;
    std::vector<std::pair<int,Board>> a;
    Rules::get().moves(p, a);
    i64 n = 0;
    for (auto& [m, q] : a) { if (q.key != Rules::get().key(q)) throw std::logic_error("board key"); n += count(q, d - 1); }
    return n;
}
static Board board(const char* f, int turn, int rights, int ep = -1) {
    Board p;
    for (int i = 56; *f; ++f) {
        if (*f == '/') i -= 16;
        else if (*f > '0' && *f < '9') i += *f - '0';
        else { int t = int(std::string(" pnbrqk").find(char(std::tolower(*f)))), s = std::isupper(*f) ? 1 : -1; p.b[i] = int8_t(t * s); if (t == 6) p.king[s < 0] = i; ++i; }
    }
    p.turn = turn; p.rights = rights; p.ep = ep;
    p.key = Rules::get().key(p);
    return p;
}
int main() {
    const Rules& r = Rules::get();
    expect(count(r.start(), 4) == 197281, "opening, four deep: 197,281");
    expect(count(board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R", 1, 15), 3) == 97862, "castling, pins and en passant: 97,862");
    expect(count(board("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8", 1, 0), 4) == 43238, "endgame en passant: 43,238");
    expect(count(board("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1", 1, 12), 3) == 9467, "promotions: 9,467");
    // Turning the board round and swapping colors must look the same to the model.
    Board p = board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R", 1, 15), q = p;
    for (int i = 0; i < 64; ++i) q.b[i] = int8_t(-p.b[i ^ 56]);
    q.turn = -1; q.king[0] = p.king[1] ^ 56; q.king[1] = p.king[0] ^ 56;
    Sym x[Chess::F + 4] = {}, y[Chess::F + 4] = {};
    Chess::look(r, p, x);
    Chess::look(r, q, y);
    expect(std::equal(x, x + Chess::F, y) && Chess::fields().size() == Chess::F && Chess::choices().size() == Chess::CF, "Black sees a board exactly as White would");
    // A model that knows nothing still finds mate in one, because the rules end the game.
    Law blank(Chess::WIN, 3, Chess::fields());
    Chess::Player me;
    me.win = &blank;
    me.depth = 2;
    Rng g(1);
    auto t = me.think(board("6k1/5ppp/8/8/8/8/8/R5K1", 1, 0), g, true);
    expect(Rules::text(t[0].move) == "a1a8" && t[0].value > UNIT, "mate in one is found from the rules alone");
    std::printf(failed ? "%d failed\n" : "all passed\n", failed);
    return failed > 0;
}
