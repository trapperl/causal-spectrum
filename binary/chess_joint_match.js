// 155 uses the same referee and UCI handshake as chess_repair_match.js (154).
// node binary/chess_joint_match.js EXE MODEL STOCKFISH SETTING FIRST COUNT OUT ARM
// Only the move history goes to the frozen player. Never forward UCI analysis.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');
const readline = require('node:readline');
const R = require('./board_rules.js');
const starts = require('../results/spectrum/echo/fresh.json').starts.selected;
const blocks = new Map([
  ['skill:0', 0], ['skill:3', 0], ['skill:5', 0], ['elo:1320', 0],
  ['elo:1400', 64], ['elo:1500', 64], ['elo:1600', 64], ['elo:1700', 64]
]);

// One request at a time. A stream of info lines cannot extend the deadline.
function engine(command, args, label) {
  const child = spawn(command, args, {stdio: ['pipe', 'pipe', 'inherit']});
  let pending, failure, closing = false;
  function done(error, answer) {
    if (error) failure = error;
    if (!pending) return;
    const {timer, resolve, reject} = pending;
    pending = null;
    clearTimeout(timer);
    if (error) reject(error);
    else resolve(answer);
  }
  for (const stream of [child, child.stdin, child.stdout]) stream.on('error', done);
  child.on('close', code => {
    if (closing && code === 0) done();
    else done(Error(label + ' stopped unexpectedly, exit code ' + code));
  });
  readline.createInterface({input: child.stdout}).on('line', line => {
    if (!pending || closing) return;
    try {
      if (/No such option|Unknown command|^info string ERROR/i.test(line))
        throw Error(label + ' rejected command ' + line);
      const reply = line.trim();
      if (pending.accept(reply)) done(null, reply);
    } catch (err) { done(err); }
  });
  function ask(lines, accept) {
    if (failure) return Promise.reject(failure);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => done(Error(label + ' timed out')), 60000);
      pending = {timer, resolve, reject, accept};
      const message = lines.join('\n') + '\n';
      if (accept) child.stdin.write(message);
      else { closing = true; child.stdin.end(message); }
    });
  }
  return {ask, kill: () => child.kill('SIGKILL')};
}

async function configure(fish, setting) {
  let name;
  const options = new Map();
  await fish.ask(['uci'], line => {
    if (line.startsWith('id name ')) name = line.slice(8).trim();
    const option = /^option name (.+) type (.+)$/.exec(line);
    if (option) options.set(option[1], option[2]);
    return line === 'uciok';
  });
  if (name !== 'Stockfish 19') throw Error('Expected Stockfish 19, found ' + name);
  const [kind, value] = setting.split(':');
  const config = [['Threads', 1], ['Hash', 16]];
  if (kind === 'elo') config.push(['UCI_LimitStrength', true], ['UCI_Elo', Number(value)]);
  else config.push(['Skill Level', Number(value)]);
  const commands = config.map(([key, v]) => {
    const spec = options.get(key) || '';
    const range = /^spin default -?\d+ min (-?\d+) max (-?\d+)$/.exec(spec);
    if (v === true ? !spec.startsWith('check ') : !range || v < +range[1] || v > +range[2])
      throw Error('Unsupported Stockfish option ' + key);
    return 'setoption name ' + key + ' value ' + v;
  });
  await fish.ask([...commands, 'isready'], s => s === 'readyok');
  return name;
}

async function game(me, fish, k, side, totals) {
  const moves = [], repetitions = new Map(), opening = starts[k].moves;
  let p = R.start(), expect = 0;
  await fish.ask(['ucinewgame', 'isready'], s => s === 'readyok');
  for (;;) {
    const key = R.key(p), n = (repetitions.get(key) || 0) + 1;
    repetitions.set(key, n);
    const legal = R.legal(p), end = R.status(p, n, legal);
    if (end) {
      if (moves.length <= opening.length) throw Error('Terminal opening');
      const result = side * end.winner;
      totals[result > 0 ? 'wins' : result < 0 ? 'losses' : 'draws']++;
      totals.endings[end.reason] = (totals.endings[end.reason] || 0) + 1;
      totals.plies += moves.length;
      return {k, side, winner: end.winner, reason: end.reason, moves};
    }
    let move;
    if (moves.length < opening.length) move = opening[moves.length];
    else if (p.turn === side) {
      // Wall time for this player's request and response, including IPC.
      // Opening plies, referee checks and Stockfish's turn are excluded.
      const history = moves.join(' ');
      const submitted = process.hrtime.bigint();
      const answer = await me.ask([history], () => true);
      totals.player_ns += process.hrtime.bigint() - submitted;
      totals.player_moves++;
      // The measure protocol appends three decision flags after the normal
      // serve reply. None of them goes to the opponent or back into play.
      const measured = /^(-?\d+(?: +-?\d+)*) ;([01]) ([01]) ([01])$/.exec(answer);
      if (!measured) throw Error('Missing or malformed measurement');
      const [, line, eligible, matched, switched] = measured;
      if (matched > eligible || switched > matched || (totals.arm === 'base' && matched !== '0'))
        throw Error('Inconsistent decision flags');
      totals.eligible += Number(eligible);
      totals.matched += Number(matched);
      totals.switched += Number(switched);
      const a = line.split(/ +/).map(Number);
      if (a.length < 5 || !a.every(Number.isSafeInteger) || a[0] !== a[4])
        throw Error('Malformed player response');
      move = a[0];
      expect = a[5] || 0;
      if (expect && legal.includes(move) && !R.legal(R.play(p, move)).includes(expect))
        throw Error('Illegal predicted reply');
    } else {
      const best = await fish.ask([
        'position startpos moves ' + moves.map(R.uci).join(' '), 'go movetime 50'
      ], s => s.startsWith('bestmove '));
      const uci = best.split(/\s+/)[1];
      move = legal.find(m => R.uci(m) === uci);
      if (expect) {
        totals.replies++;
        if (move === expect) totals.foreseen++;
        expect = 0;
      }
    }
    if (!legal.includes(move)) throw Error('Illegal move at opening ' + k + ', ply ' + moves.length);
    moves.push(move);
    p = R.play(p, move);
  }
}

async function main(args) {
  const [exe, model, stockfish, setting, start, size, out, arm] = args;
  if (args.length !== 8 || !['full', 'single', 'immediate', 'base'].includes(arm))
    throw Error('Expected arm full, single, immediate or base');
  if (arm !== 'full' && setting.startsWith('skill:'))
    throw Error('Only the full player takes the skill settings');
  const first = Number(start), count = Number(size), base = blocks.get(setting);
  if (base === undefined || !/^\d+$/.test(start) || !/^\d+$/.test(size) ||
      first < base || count < 1 || first + count > base + 64)
    throw Error('Expected EXE MODEL STOCKFISH SETTING FIRST COUNT OUT ARM within historical block');
  if (fs.existsSync(out)) throw Error('Output already exists');
  const me = engine(path.resolve(exe), ['measure', model, '4', arm], 'Player');
  const fish = engine(stockfish, [], 'Stockfish');
  try {
    const name = await configure(fish, setting);
    const totals = {arm, setting, first, count, stockfish: name, wins: 0, draws: 0, losses: 0,
                    endings: {}, plies: 0, replies: 0, foreseen: 0, player_ns: 0n, player_moves: 0,
                    eligible: 0, matched: 0, switched: 0};
    const games = [];
    for (let k = first; k < first + count; k++)
      for (const side of [1, -1]) games.push(await game(me, fish, k, side, totals));
    await Promise.all([me.ask(['Q']), fish.ask(['quit'])]);
    totals.player_ns = Number(totals.player_ns);
    if (!Number.isSafeInteger(totals.player_ns)) throw Error('Timing counter overflow');
    const tmp = out + '.' + process.pid + '.tmp';
    fs.writeFileSync(tmp, JSON.stringify({...totals, games}) + '\n', {flag: 'wx'});
    try { fs.linkSync(tmp, out); } finally { fs.unlinkSync(tmp); }
    console.log(JSON.stringify(totals));
  } finally {
    me.kill();
    fish.kill();
  }
}

main(process.argv.slice(2)).catch(err => { console.error(err.message); process.exitCode = 1; });
