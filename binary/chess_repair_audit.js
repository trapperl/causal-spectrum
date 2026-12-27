// External referee. Verify every game, then recompute the first choice on the
// preselected openings. Neither the game record nor an engine score trains a model.
// node binary/chess_repair_audit.js EXE OUTDIR
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawnSync} = require('node:child_process');
const {createHash} = require('node:crypto');
const {gzipSync} = require('node:zlib');
const R = require('./board_rules.js');
const openings = require('../results/spectrum/echo/fresh.json').starts.selected;
const settings = ['skill:0', 'skill:3', 'skill:5', 'elo:1320', 'elo:1400', 'elo:1500', 'elo:1600', 'elo:1700'];
const ratings = settings.slice(3);
const baselines = ['single', 'shuffle', 'original'];

function replay(game, k, side) {
  const {moves, winner, reason} = game;
  assert.equal(game.k, k);
  assert.equal(game.side, side);
  const opening = openings[k].moves;
  assert.deepEqual(moves.slice(0, opening.length), opening);
  const reps = new Map();
  let p = R.start();
  for (let i = 0; i <= moves.length; i++) {
    const key = R.key(p), count = (reps.get(key) || 0) + 1;
    reps.set(key, count);
    const legal = R.legal(p), end = R.status(p, count, legal);
    if (i === moves.length) assert.deepEqual(end, {winner, reason});
    else {
      assert.equal(end, null, 'Played past termination');
      assert(legal.includes(moves[i]), 'Illegal move during replay');
      p = R.play(p, moves[i]);
    }
  }
  assert(moves.length > opening.length);
}

function verifyArm(read, arm, summary, probes) {
  const primary = arm === 'repaired';
  const levels = primary ? settings : ratings;
  const folder = primary ? 'matches/' : 'matches-' + arm + '/';
  assert.equal(summary.games, levels.length * 128);
  assert.deepEqual(Object.keys(summary.settings).sort(), [...levels].sort());
  const games = {};
  const rated = {wins:0, draws:0, losses:0};
  for (const setting of levels) {
    const base = ['elo:1400', 'elo:1500', 'elo:1600', 'elo:1700'].includes(setting) ? 64 : 0;
    const totals = {wins:0, draws:0, losses:0, plies:0, replies:0, foreseen:0}, endings = {};
    games[setting] = [];
    for (let first = base; first < base + 64; first += 8) {
      const chunk = read(folder + setting.replace(':', '-') + '-' + String(first).padStart(3,'0') + '.json');
      assert.equal(chunk.arm, arm === 'single' || arm === 'shuffle' ? arm : undefined);
      assert.equal(chunk.stockfish, 'Stockfish 19');
      assert.equal(chunk.setting, setting);
      assert.equal(chunk.first, first);
      assert.equal(chunk.count, 8);
      assert.equal(chunk.games.length, 16);
      const row = {wins:0, draws:0, losses:0, plies:0}, ends = {};
      let idx = 0;
      for (let k = first; k < first + 8; k++) for (const side of [1,-1]) {
        const game = chunk.games[idx++];
        replay(game, k, side);
        const {winner, reason, moves} = game;
        row[!winner ? 'draws' : winner === side ? 'wins' : 'losses']++;
        row.plies += moves.length;
        ends[reason] = (ends[reason] || 0) + 1;
        endings[reason] = (endings[reason] || 0) + 1;
        games[setting].push({k, side, winner, reason, moves});
        // Each opening is eight plies. For Black include Stockfish's first move.
        if (primary && (setting === 'elo:1320' || setting === 'elo:1400')) {
          assert.equal(openings[k].moves.length, 8);
          const ply = side === 1 ? 8 : 9;
          assert(moves.length > ply, 'Player had no decision');
          probes.push({setting, k, side, prefix:moves.slice(0, ply), played:moves[ply]});
        }
      }
      for (const field of Object.keys(row)) assert.equal(row[field], chunk[field]);
      assert.deepEqual(ends, chunk.endings);
      // Reply predictions are not in the move log. Check sums only.
      assert(Number.isSafeInteger(chunk.foreseen) && Number.isSafeInteger(chunk.replies));
      assert(0 <= chunk.foreseen && chunk.foreseen <= chunk.replies && chunk.replies <= chunk.plies);
      for (const field of Object.keys(totals)) totals[field] += chunk[field];
    }
    const saved = summary.settings[setting];
    for (const field of Object.keys(totals)) assert.equal(totals[field], saved[field]);
    assert.deepEqual(endings, saved.endings);
    assert.equal(saved.games, 128);
    assert.equal(saved.points_x2, 2*totals.wins + totals.draws);
    if (setting.startsWith('elo:'))
      for (const field of Object.keys(rated)) rated[field] += totals[field];
  }
  const points = 2*rated.wins + rated.draws;
  for (const field of Object.keys(rated)) assert.equal(rated[field], summary.rated[field]);
  assert.equal(summary.rated.games, 640);
  assert.equal(summary.rated.points_x2, points);
  assert.equal(summary.rated.delta_x2, points - 748);
  if (primary) assert.equal(summary.matched_rated_total, points >= 748);
  return games;
}

// Same opening and setting, both colors. Each game contributes 0, 1 or 2
// half-points. An opening pair counts once, including when the two games split.
function paired(repaired, other) {
  const result = {settings:{}, total:{wins:0, ties:0, losses:0, delta_x2:0}};
  const pair = (games, i) => 2 + games[i].winner - games[i+1].winner;
  for (const setting of ratings) {
    const row = result.settings[setting] = {wins:0, ties:0, losses:0, delta_x2:0};
    for (let i = 0; i < 128; i += 2) {
      const delta = pair(repaired[setting], i) - pair(other[setting], i);
      row[delta > 0 ? 'wins' : delta < 0 ? 'losses' : 'ties']++;
      row.delta_x2 += delta;
    }
    for (const field of Object.keys(row)) result.total[field] += row[field];
  }
  return result;
}

function verify(out) {
  const read = name => JSON.parse(fs.readFileSync(path.join(out, name)));
  const summary = read('summary.json');
  assert.equal(summary.status, 'complete');
  assert.equal(summary.total_games, 2944);
  assert.deepEqual(Object.keys(summary.baselines).sort(), [...baselines].sort());
  const probes = [], pairedOpenings = {};
  const games = {repaired:verifyArm(read, 'repaired', summary, probes)};
  assert.equal(probes.length, 256);
  for (const arm of baselines) {
    const baseline = summary.baselines[arm];
    games[arm] = verifyArm(read, arm, baseline, probes);
    const result = pairedOpenings[arm] = paired(games.repaired, games[arm]);
    assert.equal(result.total.delta_x2, baseline.repair_minus_baseline_x2);
  }
  assert.equal(summary.beat_both, ['single', 'shuffle'].every(a => pairedOpenings[a].total.delta_x2 > 0));
  assert.equal(summary.beat_original, pairedOpenings.original.total.delta_x2 > 0);
  return {games, probes, pairedOpenings};
}

function compare(exe, model, probes) {
  const input = probes.map(p => p.prefix.join(' ')).join('\n') + '\nQ\n';
  function replayPlayer(control) {
    const args = ['serve', model, '4'];
    if (control) args.push(control);
    const proc = spawnSync(path.resolve(exe), args, {input, encoding:'utf8', timeout:300000});
    assert.ifError(proc.error);
    assert.equal(proc.status, 0, proc.stderr);
    const rows = proc.stdout.trim().split('\n');
    assert.equal(rows.length, probes.length);
    return rows.map((line, i) => {
      const a = line.trim().split(/\s+/).map(Number);
      assert(a.length >= 5 && a.every(Number.isSafeInteger) && a[0] === a[4]);
      if (!control) assert.equal(a[0], probes[i].played, 'Frozen player did not reproduce its actual choice');
      let p = probes[i].prefix.reduce(R.play, R.start());
      for (const m of a.slice(4)) {
        assert(R.legal(p).includes(m), 'Illegal predicted line');
        p = R.play(p, m);
      }
      return {move:R.uci(a[0]), pv:a.slice(4).map(R.uci)};
    });
  }
  const actual = replayPlayer(), controls = {};
  for (const control of ['single', 'shuffle', 'coarse', 'mirror']) {
    const alt = replayPlayer(control), examples = [];
    let changed = 0;
    for (const [i, {setting, k, side, prefix}] of probes.entries()) {
      if (actual[i].move === alt[i].move) continue;
      changed++;
      if (examples.length < 3)
        examples.push({setting, k, side, prefix:prefix.map(R.uci), actual:actual[i], control:alt[i]});
    }
    controls[control] = {changed, examples};
  }
  return {reproduced:actual.length, controls};
}

function main(exe, out) {
  const {games, probes, pairedOpenings} = verify(out);
  const impact = compare(exe, path.join(out, 'run22', 'best.txt'), probes);
  const archive = 'games.json.gz', sha256 = {};
  for (const [arm, records] of Object.entries(games))
    sha256[arm] = createHash('sha256').update(JSON.stringify(records)).digest('hex');
  let data = gzipSync(JSON.stringify(games) + '\n'), archivedGames = 2944;
  // Preserve the complete primary sweep. If the archive is too large, retain
  // the first three 1320 examples per comparator and keep full controls local.
  if (data.length > 850*1024) {
    for (const arm of baselines) games[arm] = {'elo:1320':games[arm]['elo:1320'].slice(0,3)};
    archivedGames = 1033;
    data = gzipSync(JSON.stringify(games) + '\n');
  }
  assert(data.length <= 850*1024, 'Keep oversized archive local');
  const report = JSON.stringify({...impact, pairedOpenings, verifiedGames:2944,
                                 archive, archivedGames, sha256, bytes:data.length}, null, 2);
  for (const filename of ['impact.json', archive])
    assert(!fs.existsSync(path.join(out, filename)), 'Audit output already exists');
  fs.writeFileSync(path.join(out, archive), data, {flag:'wx'});
  fs.writeFileSync(path.join(out, 'impact.json'), report + '\n', {flag:'wx'});
  console.log(report);
}

if (require.main === module) {
  assert.equal(process.argv.length, 4, 'Expected EXE OUTDIR');
  main(process.argv[2], process.argv[3]);
} else module.exports = {replay, paired};
