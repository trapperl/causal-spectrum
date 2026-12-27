// Offline protocol and game replay checks. These mocks measure no chess strength.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawnSync} = require('node:child_process');
const R = require('./board_rules.js');
const openings = require('../results/spectrum/echo/fresh.json').starts.selected;

// Use the same first-legal policy on both sides. Each process checks its input.
function mock() {
  const args = process.argv.slice(2), mode = process.env.MOCK;
  const control = process.env.MOCK_CONTROL;
  if (args.length) assert.deepEqual(args, ['serve', 'model', '4', ...(control ? [control] : [])]);
  const [kind, value] = process.env.SETTING.split(':');
  const options = ['Threads value 1', 'Hash value 16', ...(kind === 'elo'
    ? ['UCI_LimitStrength value true', 'UCI_Elo value ' + value] : ['Skill Level value ' + value])];
  let p, games = 0;
  require('node:readline').createInterface({input: process.stdin}).on('line', s => {
    if (args.length) {
      if (s === 'Q') return;
      if (mode === 'died') process.exit(2);
      p = s.split(' ').map(Number).reduce(R.play, R.start());
      const m = R.legal(p)[0], reply = R.legal(R.play(p, m))[0];
      console.log([m, 0, 0, 0, m, ...(reply ? [reply] : [])].join(' '));
    } else if (s === 'uci') {
      console.log('id name Stockfish ' + (mode === 'wrong' ? '18' : '19'));
      console.log('option name UCI_LimitStrength type check default false');
      for (const name of ['UCI_Elo', 'Skill Level', 'Threads', 'Hash'])
        console.log('option name ' + name + ' type spin default 1 min 0 max 3200 ');
      console.log('uciok');
    } else if (s.startsWith('setoption ')) assert.equal(s, 'setoption name ' + options.shift());
    else if (s === 'isready') { assert.equal(options.length, 0); console.log('readyok'); }
    else if (s === 'ucinewgame') games++;
    else if (s.startsWith('position startpos moves ')) {
      p = R.start();
      for (const m of s.split(' ').slice(3)) p = R.play(p, R.parse(p, m));
    } else if (s === 'quit') assert.equal(games, 2);
    else {
      assert.equal(s, 'go movetime 50');
      console.log('info depth 1 score cp 0');
      console.log('bestmove ' + (mode === 'illegal' ? 'a1a1' : R.uci(R.legal(p)[0])));
    }
  });
}

function test() {
  const dir = fs.mkdtempSync(path.join(process.cwd(), '.chess-referee-'));
  const exe = path.join(dir, 'mock');
  try {
    fs.writeFileSync(exe, '#!/usr/bin/env node\nrequire(' + JSON.stringify(__filename) + ')()\n', {mode: 0o700});
    function run(setting, first, mode, fail, arm = '') {
      const out = path.join(dir, setting + '-' + mode + '-' + arm + '.json');
      const cp = spawnSync(process.execPath, [path.join(__dirname, 'chess_repair_match.js'),
        exe, 'model', exe, setting, String(first), '1', out, ...(arm ? [arm] : [])],
        {env: {...process.env, MOCK: mode, MOCK_CONTROL: arm, SETTING: setting}, timeout: 30000, encoding: 'utf8'});
      assert.ifError(cp.error);
      if (fail) {
        assert.equal(cp.status, 1);
        assert.match(cp.stderr, fail);
        assert(!fs.existsSync(out));
        return;
      }
      assert.equal(cp.status, 0, cp.stderr);
      const {games, ...totals} = JSON.parse(fs.readFileSync(out));
      assert.equal(totals.arm, arm || undefined);
      assert.deepEqual(totals, JSON.parse(cp.stdout));
      assert.equal(totals.wins + totals.losses + totals.draws, 2);
      assert(totals.replies > 0 && totals.replies === totals.foreseen);
      assert.deepEqual(games.map(g => g.side), [1, -1]);
      for (const g of games) {
        assert.equal(g.k, first);
        const opening = openings[first].moves;
        assert.deepEqual(g.moves.slice(0, opening.length), opening);
        let p = R.start();
        const reps = new Map();
        for (const m of g.moves) {
          const key = R.key(p);
          reps.set(key, (reps.get(key) || 0) + 1);
          assert.equal(R.status(p, reps.get(key)), null);
          assert(R.legal(p).includes(m));
          p = R.play(p, m);
        }
        assert.deepEqual(R.status(p, (reps.get(R.key(p)) || 0) + 1), {winner: g.winner, reason: g.reason});
      }
    }
    run('elo:1500', 64, 'pass');
    run('skill:3', 0, 'pass');
    run('elo:1500', 64, 'pass', null, 'single');
    run('elo:1500', 64, 'pass', null, 'shuffle');
    run('elo:1500', 64, 'bad', /optional control/, 'wrong');
    run('elo:1320', 64, 'block', /historical block/);
    run('elo:1320', 0, 'wrong', /Expected Stockfish 19/);
    run('elo:1320', 0, 'illegal', /Illegal move/);
    run('elo:1320', 0, 'died', /stopped unexpectedly/);
    console.log('Match harness passed paired replay and rejection checks with mock engines.');
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
}

if (require.main === module) test();
else module.exports = mock;
