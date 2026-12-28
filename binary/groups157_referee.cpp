// 157B. The same legal move generator as study 156. No search or evaluation.
#define CHESS_REPAIR_TEST
#include "chess_repair.cpp"

int main() try {
    init();
    const int g4 = 30;
    for (int w : {0,1}) for (int h : {0,1}) {
        Pos p{};
        p.turn = 1;
        p.ep = -1;
        p.k[0] = w ? 61 : 37; // f8 / f5
        p.k[1] = h ? 47 : 55; // h6 / h7
        p.b[p.k[0]] = 6;
        p.b[p.k[1]] = -6;
        p.b[g4] = 4;
        p.key = fullKey(p);
        if (attacked(p.b, p.k[1], 1) || inCheck(p))
            throw logic_error("invalid starting board");
        List moves;
        legal(p, moves);
        for (int dest : {46, 54}) { // g6, g7
            const int m = g4 + 64*dest;
            if (count(moves.m, moves.m+moves.n, m) != 1)
                throw logic_error("rook move not legal exactly once");
            Pos q = play(p, m);
            if (q.turn != -1 || q.b[dest] != 4 || q.b[g4] || q.key != fullKey(q))
                throw logic_error("incorrect rook transition");
            List replies;
            legal(q, replies);
            if (!replies.n) throw logic_error("unexpected terminal board");
            int captures = 0;
            for (int i=0; i<replies.n; ++i) {
                int r = replies.m[i];
                Pos after = play(q, r);
                bool takes = ((r>>6)&63) == dest;
                if (bare(after) != takes || after.key != fullKey(after))
                    throw logic_error("invalid Black reply");
                captures += takes;
            }
            cout << w << ' ' << h << ' ' << m << ' ' << int(inCheck(q))
                 << ' ' << captures << ' ' << replies.n;
            for (int i=0; i<replies.n; ++i) cout << ' ' << replies.m[i];
            cout << '\n';
        }
    }
    return 0;
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 2;
}
