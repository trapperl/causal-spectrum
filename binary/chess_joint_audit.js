// External referee. Verify every game, then recompute the first choice on the
// preselected openings. Neither the game record nor an engine score trains a model.
// node binary/chess_joint_audit.js EXE OUTDIR OLD_EXE OLD_MODEL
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
const baselines = ['single', 'immediate', 'base'];
const {replay, paired} = require('./chess_repair_audit.js');

function verifyArm(read, arm, summary, probes, timing) {
  const primary = arm === 'full';
  const levels = primary ? settings : ratings;
  const folder = primary ? 'matches/' : 'matches-' + arm + '/';
  assert.equal(summary.games, levels.length * 128);
  assert.deepEqual(Object.keys(summary.settings).sort(), [...levels].sort());
  const games = {};
  const rated = {wins:0, draws:0, losses:0};
  const empty = {player_ns:0, player_moves:0, eligible:0, matched:0, switched:0};
  const clock = timing[arm] = {all:{...empty}, rated:{...empty}};
  for (const setting of levels) {
    const base = ['elo:1400', 'elo:1500', 'elo:1600', 'elo:1700'].includes(setting) ? 64 : 0;
    const totals = {wins:0, draws:0, losses:0, plies:0, replies:0, foreseen:0}, endings = {};
    games[setting] = [];
    for (let first = base; first < base + 64; first += 8) {
      const chunk = read(folder + setting.replace(':', '-') + '-' + String(first).padStart(3,'0') + '.json');
      assert.equal(chunk.arm, arm);
      assert.equal(chunk.stockfish, 'Stockfish 19');
      assert.equal(chunk.setting, setting);
      assert.equal(chunk.first, first);
      assert.equal(chunk.count, 8);
      assert.equal(chunk.games.length, 16);
      const row = {wins:0, draws:0, losses:0, plies:0, player_moves:0}, ends = {};
      let idx = 0;
      for (let k = first; k < first + 8; k++) for (const side of [1,-1]) {
        const game = chunk.games[idx++];
        replay(game, k, side);
        const {winner, reason, moves} = game;
        row[!winner ? 'draws' : winner === side ? 'wins' : 'losses']++;
        row.plies += moves.length;
        for (let i=openings[k].moves.length; i<moves.length; i++)
          if ((i&1 ? -1 : 1) === side) row.player_moves++;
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
      // Move totals are recomputed above. Timing and decision flags are
      // player measurements, validated for range and summed from the chunks.
      for (const field of Object.keys(empty)) assert(Number.isSafeInteger(chunk[field]));
      assert(chunk.player_ns > 0);
      assert(0 <= chunk.switched && chunk.switched <= chunk.matched &&
             chunk.matched <= chunk.eligible && chunk.eligible <= chunk.player_moves);
      if (arm === 'base') assert.equal(chunk.matched, 0);
      for (const group of ratings.includes(setting) ? [clock.all, clock.rated] : [clock.all]) {
        for (const field of Object.keys(empty)) group[field] += chunk[field];
        assert(Number.isSafeInteger(group.player_ns));
      }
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
  assert.equal(summary.rated.delta_x2, points - 635);
  if (primary) assert.equal(summary.matched_rated_total, points >= 635);
  for (const group of Object.values(clock))
    group.us_per_move = Number(BigInt(group.player_ns) / (1000n * BigInt(group.player_moves)));
  return games;
}

// V estimates the variance of the *total* difference, in half-point units
// squared. Keep exact ratios for the decision. Round up only for display.
function threshold(delta, numerator, denominator) {
  assert(Number.isSafeInteger(numerator) && numerator >= 0);
  let ceil_sqrt = 0;
  while (ceil_sqrt * ceil_sqrt * denominator < numerator) ceil_sqrt++;
  const passes = delta > 0 && delta * delta * denominator >= 4 * numerator;
  return {numerator, denominator, ceil_sqrt, passes};
}

function spread(full, control) {
  // An opening-rating observation combines the two colors. In the second
  // calculation, combine repeated opening IDs before computing the spread,
  // keeping IDs 0–63 (1320 only) and 64–127 (four settings) in separate strata.
  const clusters = new Array(128).fill(0);
  let sumSquares = 0;
  for (const rating of ratings) {
    const a = full[rating], b = control[rating];
    for (let i=0; i<128; i+=2) {
      const d = a[i].winner - a[i+1].winner - b[i].winner + b[i+1].winner;
      clusters[a[i].k] += d;
      sumSquares += d*d;
    }
  }
  const sum = (s,x) => s+x;
  const low = clusters.slice(0,64).reduce(sum,0), high = clusters.slice(64).reduce(sum,0);
  const delta = low + high;
  const clusterSquares = clusters.reduce((s,x) => s+x*x, 0);
  const pairs = threshold(delta, 320*sumSquares - delta*delta, 319);
  const grouped = threshold(delta, 64*clusterSquares - low*low - high*high, 63);
  return {delta_x2:delta, low_x2:low, high_x2:high, pairs, clusters:grouped,
          shown:pairs.passes && grouped.passes};
}

function verify(out) {
  const read = name => JSON.parse(fs.readFileSync(path.join(out, name)));
  const summary = read('summary.json');
  assert.equal(summary.status, 'complete');
  assert.equal(summary.total_games, 2944);
  assert.deepEqual(Object.keys(summary.baselines).sort(), [...baselines].sort());
  const probes = [], pairedOpenings = {}, timing = {};
  const games = {full:verifyArm(read, 'full', summary, probes, timing)};
  assert.equal(probes.length, 256);
  for (const arm of baselines) {
    const baseline = summary.baselines[arm];
    games[arm] = verifyArm(read, arm, baseline, probes, timing);
    const result = pairedOpenings[arm] = paired(games.full, games[arm]);
    result.spread = spread(games.full, games[arm]);
    assert.equal(result.total.delta_x2, result.spread.delta_x2);
    assert.equal(result.total.delta_x2, baseline.repair_minus_baseline_x2);
  }
  assert.equal(summary.beat_both, ['single', 'immediate'].every(a => pairedOpenings[a].total.delta_x2 > 0));
  assert.equal(summary.beat_base, pairedOpenings.base.total.delta_x2 > 0);
  return {games, probes, pairedOpenings, timing};
}

// Use precisely the same prefixes for all five calls. Check every field
// of the base reply (including both scores and the expected line) against
// the separately built 154 program and its original private file.
function compare(exe, model, probes, oldExe, oldModel) {
  const input = probes.map(p => p.prefix.join(' ')).join('\n') + '\nQ\n';
  function replayPlayer(arm) {
    const old = arm === '154';
    const args = old ? ['serve', oldModel, '4'] : ['serve', model, '4', arm];
    const proc = spawnSync(path.resolve(old ? oldExe : exe), args,
                           {input, encoding:'utf8', timeout:300000});
    assert.ifError(proc.error);
    assert.equal(proc.status, 0, proc.stderr);
    const rows = proc.stdout.trim().split('\n');
    assert.equal(rows.length, probes.length);
    return rows.map((line, i) => {
      assert(/^-?\d+(?:\s+-?\d+)*$/.test(line.trim()));
      const a = line.trim().split(/\s+/).map(Number);
      assert(a.length >= 5 && a.every(Number.isSafeInteger) && a[0] === a[4]);
      if (arm === 'full') assert.equal(a[0], probes[i].played, 'Frozen player changed its choice');
      let p = probes[i].prefix.reduce(R.play, R.start());
      for (const m of a.slice(4)) {
        assert(R.legal(p).includes(m), 'Illegal predicted line');
        p = R.play(p, m);
      }
      return a;
    });
  }
  const actual = replayPlayer('full'), controls = {};
  const publicLine = a => ({move:R.uci(a[0]), pv:a.slice(4).map(R.uci)});
  for (const arm of baselines) {
    const alt = replayPlayer(arm), examples = [];
    if (arm === 'base') {
      const original = replayPlayer('154');
      for (let i=0; i<probes.length; i++)
        assert(alt[i].length === original[i].length && alt[i].every((v,j) => v === original[i][j]),
               'Base differs from frozen 154 on probe ' + i);
    }
    let changed = 0;
    for (const [i, {setting, k, side, prefix}] of probes.entries()) {
      if (actual[i][0] === alt[i][0]) continue;
      changed++;
      if (examples.length < 3)
        examples.push({setting, k, side, prefix:prefix.map(R.uci),
                       actual:publicLine(actual[i]), control:publicLine(alt[i])});
    }
    controls[arm] = {changed, examples};
  }
  // Trace only the first published differences, without exposing weights.
  const examples = Object.values(controls).flatMap(c => c.examples);
  if (examples.length) {
    const histories = examples.map(ex => {
      let board = R.start();
      return ex.prefix.map(u => {
        const m = R.parse(board,u);
        board = R.play(board,m);
        return m;
      }).join(' ');
    });
    const proc = spawnSync(path.resolve(exe), ['explain', model, '4', 'full'], {
      input:histories.join('\n')+'\nQ\n', encoding:'utf8', timeout:120000});
    assert.ifError(proc.error);
    assert.equal(proc.status,0,proc.stderr);
    const traces = proc.stdout.trim().split('\n').map(row => JSON.parse(row));
    assert.equal(traces.length,examples.length);
    for (const [i,t] of traces.entries()) {
      const ex = examples[i];
      assert.equal(t.switched ? t.alternative : t.base, ex.actual.move);
      assert.equal(t.switched ? t.base : t.alternative, ex.control.move);
      assert(t.eligible && Array.isArray(t.active));
      ex.full_trace = t;
    }
  }
  return {reproduced:actual.length, base_reproduced:probes.length, controls};
}

function main(exe, out, oldExe, oldModel) {
  const {games, probes, pairedOpenings, timing} = verify(out);
  const impact = compare(exe, path.join(out, 'run15522', 'best.txt'), probes, oldExe, oldModel);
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
  const report = JSON.stringify({...impact, pairedOpenings, timing, verifiedGames:2944,
                                 archive, archivedGames, sha256, bytes:data.length}, null, 2);
  for (const filename of ['impact.json', archive])
    assert(!fs.existsSync(path.join(out, filename)), 'Audit output already exists');
  fs.writeFileSync(path.join(out, archive), data, {flag:'wx'});
  fs.writeFileSync(path.join(out, 'impact.json'), report + '\n', {flag:'wx'});
  console.log(report);
}

if (require.main === module) {
  assert.equal(process.argv.length, 6, 'Expected EXE OUTDIR OLD_EXE OLD_MODEL');
  main(...process.argv.slice(2));
} else module.exports = {compare, verify, spread, threshold};
