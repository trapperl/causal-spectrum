// Offline protocol and game replay checks. These mocks measure no chess strength.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawnSync} = require('node:child_process');
const R = require('./board_rules.js');
const openings = require('../results/spectrum/echo/fresh.json').starts.selected;

function mock() {
  // Reuse the 154 mock opponent, including its UCI settings checks.
  if (process.argv.length === 2) return require('./test_chess_repair_match.js')();
  const arm = process.env.MOCK_CONTROL, mode = process.env.MOCK;
  assert.deepEqual(process.argv.slice(2), ['measure', 'model', '4', arm]);
  let i = 0;
  require('node:readline').createInterface({input:process.stdin}).on('line', line => {
    if (line === 'Q') return;
    if (mode === 'died') process.exit(2);
    const p = line.split(' ').map(Number).reduce(R.play, R.start());
    const m = R.legal(p)[0], reply = R.legal(R.play(p,m))[0];
    let suffix = arm === 'base' ? ' ;1 0 0' : [' ;1 1 1',' ;1 1 0',' ;1 0 0',' ;0 0 0'][i++ % 4];
    if (mode === 'missing') suffix = '';
    if (mode === 'malformed') suffix = ' ;2 0 0';
    if (mode === 'badflags') suffix = ' ;0 0 1';
    if (mode === 'badbase') suffix = ' ;1 1 0';
    console.log([m,0,0,0,m,...(reply ? [reply] : [])].join(' ') + suffix);
  });
}

function test() {
  const dir = fs.mkdtempSync(path.join(process.cwd(), '.chess-referee-'));
  const exe = path.join(dir, 'mock');
  try {
    fs.writeFileSync(exe, '#!/usr/bin/env node\nrequire(' + JSON.stringify(__filename) + ')()\n', {mode: 0o700});
    function run(setting, first, mode, fail, arm = 'full') {
      const out = path.join(dir, setting + '-' + mode + '-' + arm + '.json');
      const cp = spawnSync(process.execPath, [path.join(__dirname, 'chess_joint_match.js'),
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
      assert.equal(totals.arm, arm);
      assert.deepEqual(totals, JSON.parse(cp.stdout));
      assert.equal(totals.wins + totals.losses + totals.draws, 2);
      assert(totals.replies > 0 && totals.replies === totals.foreseen);
      assert(Number.isSafeInteger(totals.player_ns) && totals.player_ns > 0);
      let own = 0;
      assert.deepEqual(games.map(g => g.side), [1, -1]);
      for (const g of games) {
        assert.equal(g.k, first);
        const opening = openings[first].moves;
        assert.deepEqual(g.moves.slice(0, opening.length), opening);
        let p = R.start();
        const reps = new Map();
        for (const [ply, m] of g.moves.entries()) {
          if (ply >= opening.length && p.turn === g.side) own++;
          const key = R.key(p);
          reps.set(key, (reps.get(key) || 0) + 1);
          assert.equal(R.status(p, reps.get(key)), null);
          assert(R.legal(p).includes(m));
          p = R.play(p, m);
        }
        assert.deepEqual(R.status(p, (reps.get(R.key(p)) || 0) + 1), {winner: g.winner, reason: g.reason});
      }
      assert.equal(totals.player_moves, own);
      assert.equal(totals.eligible, arm === 'base' ? own : own - (own >> 2));
      assert.equal(totals.matched, arm === 'base' ? 0 : 2*(own >> 2) + Math.min(2, own % 4));
      assert.equal(totals.switched, arm === 'base' ? 0 : (own+3) >> 2);
    }
    run('elo:1500', 64, 'pass');
    run('skill:3', 0, 'pass');
    run('elo:1500', 64, 'pass', null, 'single');
    run('elo:1500', 64, 'pass', null, 'immediate');
    run('elo:1500', 64, 'pass', null, 'base');
    run('elo:1500', 64, 'bad', /Expected arm/, 'shuffle');
    run('elo:1500', 64, 'bad', /Expected arm/, '');
    run('skill:0', 0, 'bad', /Only the full/, 'base');
    run('elo:1320', 64, 'block', /historical block/);
    run('elo:1320', 0, 'wrong', /Expected Stockfish 19/);
    run('elo:1320', 0, 'illegal', /Illegal move/);
    run('elo:1320', 0, 'died', /stopped unexpectedly/);
    run('elo:1320', 0, 'missing', /malformed measurement/);
    run('elo:1320', 0, 'malformed', /malformed measurement/);
    run('elo:1320', 0, 'badflags', /Inconsistent decision flags/);
    run('elo:1320', 0, 'badbase', /Inconsistent decision flags/, 'base');
    console.log('Match harness passed paired replay and rejection checks with mock engines.');
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
}

if (require.main === module) test();
else module.exports = mock;
