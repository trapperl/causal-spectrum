// Read-only independent check of the public 154 archive. No private players,
// local training directories or Stockfish installation required.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {gunzipSync} = require('node:zlib');
const {createHash} = require('node:crypto');
const R = require('./board_rules.js');
const openings = require('../results/spectrum/echo/fresh.json').starts.selected;
const dir = path.resolve(__dirname, '../results/154-chess-repair');
const read = file => fs.readFileSync(path.join(dir, file));
const games = JSON.parse(gunzipSync(read('games.json.gz'), {maxOutputLength:32*1024*1024}));
const report = JSON.parse(read('summary.json')), audit = JSON.parse(read('impact.json'));
const ratings = ['elo:1320','elo:1400','elo:1500','elo:1600','elo:1700'];
const arms = ['repaired','single','shuffle','original'];
assert.equal(report.revision, '349cf3029c9e0c7d4309ff6ab034c32e5502a8fa');
assert.equal(report.status, 'complete');
assert.equal(report.player.seed, 22);
assert.equal(audit.archivedGames, 2944);
assert.deepEqual(Object.keys(games).sort(), [...arms].sort());
for (const seed of [21,22]) {
  const t = report.training[seed];
  assert.equal(t.seed, seed);
  assert.equal(t.games, t.rounds*3648);
  assert.equal(t.fit_games, t.rounds*2048);
  assert.equal(t.selected_fit_games, t.selected_round*2048);
  assert.equal(t.threads, 13);
  assert.equal(t.depth, 2);
  assert(t.seconds >= 900);
  assert.equal(t.selected_classes + t.merges_beyond_reflection, 184);
}

function checkGame(game, opening, side) {
  assert.equal(game.k, opening);
  assert.equal(game.side, side);
  assert.deepEqual(game.moves.slice(0,8), openings[opening].moves);
  const reps = new Map();
  let board = R.start(), ply = 0;
  for (;;) {
    const key = R.key(board), n = (reps.get(key)||0)+1;
    reps.set(key, n);
    const legal = R.legal(board), end = R.status(board, n, legal);
    if (end) {
      assert.deepEqual(end, {winner:game.winner, reason:game.reason});
      assert.equal(ply, game.moves.length);
      return 1 + side*end.winner;
    }
    assert(legal.includes(game.moves[ply]), 'Missing or illegal move');
    board = R.play(board, game.moves[ply++]);
  }
}

function checkTotals(points, row) {
  const counts = [0,0,0];
  for (const value of points) counts[2-value]++;
  assert.deepEqual(counts, [row.wins,row.draws,row.losses]);
  assert.equal(points.length, row.games);
  assert.equal(2*counts[0]+counts[1], row.points_x2);
}

const scores = {};
let n = 0;
for (const arm of arms) {
  const primary = arm === 'repaired';
  const totals = primary ? report : report.baselines[arm];
  const records = games[arm], points = scores[arm] = [];
  const sha = createHash('sha256').update(JSON.stringify(records)).digest('hex');
  assert.equal(sha, audit.sha256[arm]);
  const settings = primary ? [...ratings,'skill:0','skill:3','skill:5'] : ratings;
  assert.deepEqual(Object.keys(records).sort(), [...settings].sort());
  for (const setting of settings) {
    const first = ratings.indexOf(setting) > 0 ? 64 : 0;
    assert.equal(records[setting].length, 128);
    const row = records[setting].map((game,i) => checkGame(game, first+(i>>1), (i&1)?-1:1));
    checkTotals(row, totals.settings[setting]);
    if (ratings.includes(setting)) points.push(...row);
    n += row.length;
  }
  checkTotals(points, totals.rated);
  console.log(arm, totals.rated.points_x2, 'rated half-points out of 1280');
  if (primary) continue;
  const pairs = [0,0,0];
  for (let i=0; i<640; i+=2) {
    const diff = scores.repaired[i]+scores.repaired[i+1]-points[i]-points[i+1];
    pairs[diff>0 ? 0 : diff<0 ? 2 : 1]++;
  }
  const result = audit.pairedOpenings[arm].total;
  assert.deepEqual(pairs, [result.wins,result.ties,result.losses]);
  assert.equal(result.delta_x2, report.rated.points_x2-totals.rated.points_x2);
}
assert.equal(n, 2944);
for (const control of Object.values(audit.controls)) for (const ex of control.examples) {
  const row = games.repaired[ex.setting].find(g => g.side===ex.side && g.k===ex.k);
  assert.deepEqual(row.moves.slice(0,ex.prefix.length).map(R.uci), ex.prefix);
  assert.equal(R.uci(row.moves[ex.prefix.length]), ex.actual.move);
  assert.notEqual(ex.actual.move, ex.control.move);
  for (const line of [ex.actual,ex.control]) {
    let board = R.start();
    assert.equal(line.pv[0], line.move);
    for (const s of [...ex.prefix,...line.pv]) {
      const move = R.parse(board,s);
      assert(R.legal(board).includes(move));
      board = R.play(board,move);
    }
  }
}
console.log('Verified all', n, 'games, openings, results and paired scores.');
