// Run with node binary/test_board_rules.js. No installed packages needed.
'use strict';
const assert = require('node:assert/strict');
const R = require('./board_rules.js');

function perft(pos, depth) {
  const moves=R.legal(pos);
  if (depth===1) return moves.length;
  let count=0;
  for (const m of moves) count+=perft(R.play(pos,m),depth-1);
  return count;
}
function advance(pos, ...notation) {
  return notation.reduce((p, s)=>R.play(p,R.parse(p,s)),pos);
}
function notationCheck(pos) {
  const before=R.fen(pos);
  assert.deepEqual(R.fromFen(before),pos);
  for (const m of R.legal(pos)) {
    assert.equal(R.parse(pos,R.uci(m)),m);
    assert.equal(R.parse(pos,R.san(pos,m)),m);
    const child=R.play(pos,m);
    assert.notEqual(child.b,pos.b);
    assert.equal(R.attacked(child,pos.turn>0?child.wk:child.bk,-pos.turn),false);
  }
  assert.equal(R.fen(pos),before);
}

// Standard perft positions cover castling rights, pins, en passant,
// discovered checks, double checks, evasions and underpromotions.
for (const [position, counts] of [
  [R.start(), [20,400,8902,197281]],
  [R.fromFen('r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1'),
    [48,2039,97862]],
  [R.fromFen('8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1'), [14,191,2812,43238]],
  [R.fromFen('r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1'),
    [6,264,9467]],
  [R.fromFen('rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8'),
    [44,1486,62379]]
]) {
  counts.forEach((n,i)=>assert.equal(perft(position,i+1),n));
  notationCheck(position);
}

// Repetition ignores move counters and unavailable en passant rights.
const first=advance(R.start(),'e4');
assert.equal(R.fen(first),'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1');
assert.equal(R.key(first),R.key(advance(first,'Nf6','Nf3','Ng8','Ng1')));
const ep=advance(first,'a6','e5','d5');
assert.notEqual(R.key(ep),R.key({...ep,ep:-1}));
const took=advance(ep,'exd6');
assert.equal(took.b[R.index('d5')],0);
assert.equal(took.b[R.index('d6')],1);
const pinned=R.fromFen('k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1');
assert.equal(R.key(pinned),R.key({...pinned,ep:-1}));
assert.ok(R.pseudo(pinned).map(R.uci).includes('e5d6'));
assert.throws(()=>R.parse(pinned,'e5d6'));

const castles=R.fromFen('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');
assert.equal(R.fen(advance(castles,'0-0','O-O-O')),'2kr3r/8/8/8/8/8/8/R4RK1 w - - 2 2');
assert.equal(advance(castles,'Rxa8+').rights,5);
assert.throws(()=>R.parse(R.fromFen('k4r2/8/8/8/8/8/8/4K2R w K - 0 1'),'O-O'));
const promo=R.fromFen('7k/P7/8/8/8/8/8/4K3 w - - 0 1');
notationCheck(promo);
assert.equal(advance(promo,'a7a8n').b[56],2);
assert.equal(advance(promo,'a8=Q+').b[56],5);
const amb=R.fromFen('7k/8/8/8/8/8/8/1N1NK3 w - - 0 1');
notationCheck(amb);
assert.throws(()=>R.parse(amb,'Nc3'));
assert.equal(R.san(amb,R.parse(amb,'b1c3')),'Nbc3');
assert.throws(()=>R.parse(R.start(),'e2e5'));

const mate=advance(R.start(),'f3','e5','g4');
assert.equal(R.san(mate,R.parse(mate,'d8h4')),'Qh4#');
assert.deepEqual(R.status(advance(mate,'Qh4#')),{winner:-1,reason:'checkmate'});
assert.deepEqual(R.status(R.fromFen('7k/5K2/6Q1/8/8/8/8/8 b - - 0 1')),
                 {winner:0,reason:'stalemate'});
assert.equal(R.status(R.start(),3).reason,'threefold repetition');
assert.equal(R.status({...R.start(),half:100}).reason,'fifty-move rule');
assert.equal(R.status(R.fromFen('7k/8/8/8/5b2/8/8/2B1K3 w - - 0 1')).reason,
             'insufficient material');
assert.equal(R.status(R.fromFen('7k/8/8/8/6b1/8/8/2B1K3 w - - 0 1')),null);
assert.equal(R.status(amb),null);
console.log('Board rules passed five perft suites, notation round trips, special moves and outcomes.');
