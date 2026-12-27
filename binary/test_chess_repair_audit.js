// No Stockfish required. Deterministic fixtures exercise all 2,944 slots.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const {gunzipSync} = require('node:zlib');
const R = require('./board_rules.js');
const openings = require('../results/spectrum/echo/fresh.json').starts.selected;
const {replay, paired} = require('./chess_repair_audit.js');

function mock() {
  const [cmd, model, depth, control] = process.argv.slice(2);
  assert.equal(cmd, 'serve');
  assert.equal(depth, '4');
  assert(model.endsWith('run22/best.txt'));
  for (const line of fs.readFileSync(0, 'utf8').trim().split('\n')) {
    if (line === 'Q') break;
    const p = line.split(' ').map(Number).reduce(R.play, R.start());
    const moves = R.legal(p);
    const m = control === 'single' || control === 'shuffle' ? moves.at(-1) : moves[0];
    console.log(m, 0, 0, 0, m);
  }
}

function fixture({moves:opening}, k) {
  const moves = opening.slice(), reps = new Map();
  let p = R.start();
  for (let i = 0;; i++) {
    const key = R.key(p), count = (reps.get(key) || 0) + 1;
    reps.set(key, count);
    const legal = R.legal(p), end = R.status(p, count, legal);
    if (end) return {k, moves, ...end};
    if (i === moves.length) moves.push(legal[0]);
    p = R.play(p, moves[i]);
  }
}

function test() {
  const fixtures = openings.slice(0,128).map(fixture);
  const g = {...fixtures[0], side:1};
  assert.throws(() => replay(g, 0, -1));
  assert.throws(() => replay({...g, reason:'wrong'}, 0, 1));
  assert.throws(() => replay({...g, moves:[...g.moves, 0]}, 0, 1));
  assert.throws(() => replay({...g, moves:[...g.moves.slice(0,8), 0]}, 0, 1));
  const wins = {}, draws = {};
  for (const rating of [1320,1400,1500,1600,1700]) {
    const key = 'elo:' + rating;
    draws[key] = Array.from({length:128}, () => ({winner:0}));
    wins[key] = draws[key].slice();
    wins[key][0] = {winner:1};  // White win
    wins[key][1] = {winner:-1}; // Black win
    wins[key][3] = {winner:1};  // Black loss
  }
  assert.deepEqual(paired(wins, draws).total, {wins:5, ties:310, losses:5, delta_x2:5});
  const dir = fs.mkdtempSync(path.join(process.cwd(), '.audit-'));
  try {
    fs.mkdirSync(path.join(dir, 'matches'));
    const arms = ['single', 'shuffle', 'original'];
    for (const arm of arms) fs.mkdirSync(path.join(dir, 'matches-' + arm));
    const settings = {};
    for (const level of [0,3,5,1320,1400,1500,1600,1700]) {
      const setting = (level < 10 ? 'skill:' : 'elo:') + level;
      const base = level < 1400 ? 0 : 64;
      const totals = {wins:0, draws:0, losses:0, plies:0, endings:{}, replies:0, foreseen:0};
      const row = settings[setting] = {...totals, games:128, endings:{}};
      for (let first = base; first < base+64; first += 8) {
        const chunk = {...totals, endings:{}, stockfish:'Stockfish 19', setting, first, count:8, games:[]};
        for (let k = first; k < first + 8; k++) for (const side of [1,-1]) {
          const game = {...fixtures[k], side};
          chunk.games.push(game);
          for (const a of [chunk, row]) {
            a[game.winner ? game.winner === side ? 'wins' : 'losses' : 'draws']++;
            a.plies += game.moves.length;
            a.endings[game.reason] = (a.endings[game.reason] || 0) + 1;
          }
        }
        const name = setting.replace(':','-') + '-' + String(first).padStart(3,'0') + '.json';
        fs.writeFileSync(path.join(dir, 'matches', name), JSON.stringify(chunk));
        if (level >= 1320) for (const arm of arms)
          fs.writeFileSync(path.join(dir, 'matches-' + arm, name),
            JSON.stringify(arm === 'original' ? chunk : {...chunk, arm}));
      }
      row.points_x2 = 2*row.wins + row.draws;
    }
    const rated = {games:640, points_x2:640, delta_x2:-108, wins:0, draws:0, losses:0};
    for (const [setting, row] of Object.entries(settings)) if (setting.startsWith('elo:'))
      for (const field of ['wins', 'draws', 'losses']) rated[field] += row[field];
    const levels = Object.fromEntries(Object.entries(settings).filter(([s]) => s.startsWith('elo:')));
    const baselines = {};
    for (const arm of arms) baselines[arm] = {games:640, settings:levels, rated, repair_minus_baseline_x2:0};
    fs.writeFileSync(path.join(dir, 'summary.json'), JSON.stringify({
      status:'complete', games:1024, total_games:2944, settings, rated, matched_rated_total:false,
      baselines, beat_both:false, beat_original:false
    }));
    const exe = path.join(dir, 'mock');
    fs.writeFileSync(exe, '#!/usr/bin/env node\nrequire(' + JSON.stringify(__filename) + ')()\n', {mode:0o700});
    const cp = spawnSync(process.execPath, [path.join(__dirname, 'chess_repair_audit.js'), exe, dir],
      {encoding:'utf8', timeout:120000});
    assert.ifError(cp.error);
    assert.equal(cp.status, 0, cp.stderr);
    const impact = JSON.parse(cp.stdout);
    assert.deepEqual(impact, JSON.parse(fs.readFileSync(path.join(dir, 'impact.json'))));
    assert.equal(impact.verifiedGames, 2944);
    assert.equal(impact.archivedGames, 2944);
    assert.equal(impact.reproduced, 256);
    assert(impact.controls.single.changed > 0 && impact.controls.shuffle.changed > 0);
    assert.equal(impact.controls.coarse.changed, 0);
    assert.equal(impact.controls.mirror.changed, 0);
    const games = JSON.parse(gunzipSync(fs.readFileSync(path.join(dir, impact.archive))));
    assert.deepEqual(games.repaired['elo:1320'][0], g);
    for (const arm of arms) {
      assert.deepEqual(games[arm]['elo:1320'][0], g);
      assert.equal(impact.pairedOpenings[arm].total.ties, 320);
    }
    console.log('Passed full audit on mock fixtures and rejection tests.');
  } finally { fs.rmSync(dir, {recursive:true, force:true}); }
}

if (require.main === module) test();
else module.exports = mock;
