// No Stockfish required. Deterministic fixtures exercise all 2,944 slots.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const {gunzipSync} = require('node:zlib');
const R = require('./board_rules.js');
const openings = require('../results/spectrum/echo/fresh.json').starts.selected;
const {compare, verify, spread, threshold} = require('./chess_joint_audit.js');

function mock() {
  const [cmd, model, depth, control] = process.argv.slice(2);
  assert(cmd==='serve' || cmd==='explain');
  assert.equal(depth, '4');
  if (control) {
    assert(['full','base','single','immediate'].includes(control));
    assert(model.endsWith('run15522/best.txt'));
  } else {
    assert(['archived','wrong-score'].includes(model));
  }
  for (const line of fs.readFileSync(0, 'utf8').trim().split('\n')) {
    if (line === 'Q') break;
    const p = line.split(' ').map(Number).reduce(R.play, R.start());
    const moves = R.legal(p);
    if (cmd==='explain') {
      console.log(JSON.stringify({base:R.uci(moves[0]), alternative:R.uci(moves.at(-1)),
                                  eligible:1, switched:0, active:[]}));
      continue;
    }
    const m = control === 'single' || control === 'immediate' ? moves.at(-1) : moves[0];
    console.log(m, model === 'wrong-score' ? 1 : 0, 0, 0, m);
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

function testSpread() {
  assert.deepEqual(threshold(4, 12, 3), {numerator:12, denominator:3, ceil_sqrt:2, passes:true});
  assert.equal(threshold(4,13,3).passes,false);
  assert.equal(threshold(-9,0,319).passes,false);
  assert.equal(threshold(0,0,319).passes,false);
  // Eight wins at just two repeated IDs pass the first test, not the second.
  const full = {}, base = {};
  for (const level of [1320,1400,1500,1600,1700]) {
    const s = 'elo:' + level, offset = level===1320 ? 0 : 64;
    base[s] = Array.from({length:128}, (_,i) => ({k:offset+(i>>1),winner:0}));
    full[s] = base[s].map((g,i) => ({...g,winner:level!==1320 && (i===0 || i===2) ? 1 : 0}));
  }
  const s = spread(full,base);
  assert.deepEqual(s.pairs, {numerator:2496,denominator:319,ceil_sqrt:3,passes:true});
  assert.deepEqual(s.clusters, {numerator:1984,denominator:63,ceil_sqrt:6,passes:false});
  assert.equal(s.delta_x2,8);
  assert(!s.shown);
  for (let i=0; i<128; i+=2) full['elo:1320'][i+1].winner = -1;
  const r = spread(full,base);
  assert.deepEqual([r.low_x2,r.high_x2],[64,8]);
  assert.equal(r.clusters.numerator,1984);
  assert(r.shown && !spread(base,full).shown);
}

function test() {
  testSpread();
  const fixtures = openings.slice(0,128).map(fixture);
  const g = {...fixtures[0], side:1};
  const dir = fs.mkdtempSync(path.join(process.cwd(), '.audit-'));
  try {
    fs.mkdirSync(path.join(dir, 'matches'));
    const arms = ['single', 'immediate', 'base'];
    for (const arm of arms) fs.mkdirSync(path.join(dir, 'matches-' + arm));
    const settings = {};
    for (const level of [0,3,5,1320,1400,1500,1600,1700]) {
      const setting = (level < 10 ? 'skill:' : 'elo:') + level;
      const base = level < 1400 ? 0 : 64;
      const totals = {wins:0, draws:0, losses:0, plies:0, endings:{}, replies:0, foreseen:0};
      const row = settings[setting] = {...totals, games:128, endings:{}};
      for (let first = base; first < base+64; first += 8) {
        const chunk = {...totals, endings:{}, stockfish:'Stockfish 19', setting, first, count:8,
                       games:[], player_ns:0, player_moves:0};
        for (let k = first; k < first + 8; k++) for (const side of [1,-1]) {
          const game = {...fixtures[k], side};
          chunk.games.push(game);
          for (let i=openings[k].moves.length; i<game.moves.length; i++)
            if ((i&1 ? -1 : 1) === side) chunk.player_moves++;
          for (const a of [chunk, row]) {
            a[game.winner ? game.winner === side ? 'wins' : 'losses' : 'draws']++;
            a.plies += game.moves.length;
            a.endings[game.reason] = (a.endings[game.reason] || 0) + 1;
          }
        }
        chunk.player_ns = chunk.player_moves * (level < 1320 ? 4000 : 2999);
        Object.assign(chunk, {eligible:7, matched:4, switched:1});
        const name = setting.replace(':','-') + '-' + String(first).padStart(3,'0') + '.json';
        fs.writeFileSync(path.join(dir, 'matches', name), JSON.stringify({...chunk, arm:'full'}));
        if (level >= 1320) for (const arm of arms)
          fs.writeFileSync(path.join(dir, 'matches-' + arm, name),
            JSON.stringify({...chunk, arm, ...(arm==='base' ? {matched:0, switched:0} : {})}));
      }
      row.points_x2 = 2*row.wins + row.draws;
    }
    const rated = {games:640, points_x2:640, delta_x2:5, wins:0, draws:0, losses:0};
    for (const [setting, row] of Object.entries(settings)) if (setting.startsWith('elo:'))
      for (const field of ['wins', 'draws', 'losses']) rated[field] += row[field];
    const levels = Object.fromEntries(Object.entries(settings).filter(([s]) => s.startsWith('elo:')));
    const baselines = {};
    for (const arm of arms) baselines[arm] = {games:640, settings:levels, rated, repair_minus_baseline_x2:0};
    fs.writeFileSync(path.join(dir, 'summary.json'), JSON.stringify({
      status:'complete', games:1024, total_games:2944, settings, rated, matched_rated_total:true,
      baselines, beat_both:false, beat_base:false
    }));
    const exe = path.join(dir, 'mock');
    fs.writeFileSync(exe, '#!/usr/bin/env node\nrequire(' + JSON.stringify(__filename) + ')()\n', {mode:0o700});
    const probe = {prefix:g.moves.slice(0,8), played:g.moves[8]};
    // A different score with the same best move must fail the frozen baseline check.
    const model = path.join(dir,'run15522/best.txt');
    assert.throws(() => compare(exe,model,[probe],exe,'wrong-score'), /Base differs/);
    assert.throws(() => compare(exe,model,[{...probe,played:0}],exe,'archived'), /changed its choice/);
    const cp = spawnSync(process.execPath, [path.join(__dirname, 'chess_joint_audit.js'), exe, dir, exe, 'archived'],
      {encoding:'utf8', timeout:120000});
    assert.ifError(cp.error);
    assert.equal(cp.status, 0, cp.stderr);
    const impact = JSON.parse(cp.stdout);
    assert.deepEqual(impact, JSON.parse(fs.readFileSync(path.join(dir, 'impact.json'))));
    assert.equal(impact.verifiedGames, 2944);
    assert.equal(impact.archivedGames, 2944);
    assert.equal(impact.reproduced, 256);
    assert.equal(impact.base_reproduced, 256);
    assert(impact.timing.full.all.player_moves > impact.timing.full.rated.player_moves);
    assert(impact.timing.full.all.player_ns > impact.timing.full.rated.player_ns);
    assert.equal(impact.timing.full.rated.us_per_move,2);
    assert.equal(impact.timing.full.rated.eligible,7*40);
    assert.equal(impact.timing.full.rated.matched,4*40);
    assert.equal(impact.timing.full.all.switched,64);
    for (const arm of ['single','immediate']) {
      const c = impact.controls[arm];
      assert(c.changed > 0);
      assert.equal(c.examples.length, 3);
      for (const ex of c.examples) {
        assert.equal(ex.actual.move, ex.actual.pv[0]);
        assert.notEqual(ex.actual.move, ex.control.move);
        assert.equal(ex.prefix.length, ex.side === 1 ? 8 : 9);
      }
    }
    assert.equal(impact.controls.base.changed, 0);
    const games = JSON.parse(gunzipSync(fs.readFileSync(path.join(dir, impact.archive))));
    assert.deepEqual(games.full['elo:1320'][0], g);
    for (const arm of arms) {
      const expected = {...impact.timing.full.rated, ...(arm==='base' ? {matched:0, switched:0} : {})};
      assert.deepEqual(impact.timing[arm].all,expected);
      assert.deepEqual(impact.timing[arm].rated,expected);
      assert(!impact.pairedOpenings[arm].spread.shown);
      assert.equal(impact.pairedOpenings[arm].spread.clusters.numerator,0);
      assert.deepEqual(games[arm]['elo:1320'][0], g);
      assert.equal(impact.pairedOpenings[arm].total.ties, 320);
    }
    const file = path.join(dir, 'matches', 'skill-0-000.json');
    const saved = JSON.parse(fs.readFileSync(file));
    for (const chunk of [{...saved, arm:'single'}, {...saved, wins:-1},
                         {...saved, player_ns:0}, {...saved, player_moves:1},
                         {...saved, eligible:saved.player_moves+1}, {...saved, matched:8},
                         {...saved, switched:5}, {...saved, switched:undefined},
                         {...saved, games:[{...g,moves:[...g.moves,0]},...saved.games.slice(1)]}]) {
      fs.writeFileSync(file, JSON.stringify(chunk));
      assert.throws(() => verify(dir));
    }
    console.log('Passed 2,944 mock games, timing, paired spreads, frozen replies and rejection checks.');
  } finally { fs.rmSync(dir, {recursive:true, force:true}); }
}

if (require.main === module) test();
else module.exports = mock;
