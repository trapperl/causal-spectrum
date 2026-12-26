"""Inspect integer training and inference, then compare supported menus to the referee."""
import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile

from echo_check import checkpoint_check, code_check, partition_check, source_check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ECHO = ROOT / 'results/spectrum/echo'
CHECKPOINT = '28c9c031d3ed63dd50813306ce693c3ecff6de8c1a732d35941b8268ff5cd76b'

# This process supplies true positions only for menu verification, never to
# the tracking experiment. The observer binary receives no reference actions.
REFERENCE = r"""
const fs=require('node:fs'), R=require('./board_rules.js');
const games=JSON.parse(fs.readFileSync(process.argv[1],'utf8'));
function row(tag,p,ply,last,played){
  const actions=R.legal(p);
  if(played && !actions.includes(played)) throw Error('Illegal recording '+tag);
  console.log([tag,p.turn,ply,last,p.rights,p.ep,...p.b,played,...actions].join(' '));
}
if(!games.length) throw Error('Empty recording set');
for(const {id,moves} of games){
  if(!moves.length) throw Error('Empty game '+id);
  let p=R.start();
  for(const [ply,m] of moves.entries()){
    row(id,p,ply,moves[ply-1]||0,m);
    p=R.play(p,m);
  }
}
for(const [tag,fen,last] of [
  ['castle-w','r3k2r/8/8/8/8/8/8/R3K2R w KQkq -'],
  ['castle-b','r3k2r/8/8/8/8/8/8/R3K2R b KQkq -'],
  ['transit','4kr2/8/8/8/8/8/8/R3K2R w KQ -'],
  ['in-check','4r1k1/8/8/8/8/8/8/R3K2R w KQ -'],
  ['ep-w','4k3/8/8/3pP3/8/8/8/4K3 w - d6',51+64*35],
  ['ep-b','4k3/8/8/8/3Pp3/8/8/4K3 b - d3',11+64*27],
  ['ep-pin','4r1k1/8/8/3pP3/8/8/8/4K3 w - d6',51+64*35],
  ['promote-w','1r2k3/P7/8/8/8/8/7p/4K1R1 w - -'],
  ['promote-b','1r2k3/P7/8/8/8/8/7p/4K1R1 b - -'],
  ['mate','7k/6Q1/6K1/8/8/8/8/8 b - -'],
  ['stalemate','7k/5Q2/6K1/8/8/8/8/8 b - -']
]) row(tag,R.fromFen(fen),0,last||0,0);
"""


def supported(keys, side, board, move):
    """Look up a full or fallback transition context in the frozen evidence."""
    src, dst = move & 63, (move >> 6) & 63
    coarse = ((2 * abs(board[src]) + bool(board[dst])) * 8 + (move >> 12)) * 64
    dx = min(6, max(0, (dst & 7) - (src & 7) + 3))
    dy = min(6, max(0, side * ((dst >> 3) - (src >> 3)) + 3))
    return coarse + 1 + 7 * dx + dy in keys or coarse in keys


def menu_check(exe, results, games, model):
    source = subprocess.check_output(
        ['node', '-e', REFERENCE, games], cwd=HERE, text=True).splitlines()
    entries = [line.split() for line in source]
    inputs = ''.join(' '.join(row[1:70]) + '\n' for row in entries)
    answers = subprocess.check_output([exe, 'menus', results], cwd=ROOT,
                                      input=inputs, text=True).splitlines()
    keys = {key for key, _, _ in model[3]}
    stats = [Counter(), Counter()]
    for row, line in zip(entries, answers, strict=True):
        side, ply = map(int, row[1:3])
        board = list(map(int, row[6:70]))
        played = int(row[70])
        legal = set(map(int, row[71:]))
        expected = {m for m in legal if supported(keys, side, board, m)}
        actual = list(map(int, line.split()))
        if sorted(actual) != sorted(expected):
            raise ValueError(f'Menu error in {row[0]} at ply {ply}. '
                             f'Extra {sorted(set(actual)-expected)}, missing {sorted(expected-set(actual))}, '
                             f'duplicates {len(actual)-len(set(actual))}')
        counts = stats[int(played == 0)]
        counts.update(positions=1, legal=len(legal), supported=len(expected),
                      unmodeled_recorded_moves=int(bool(played) and played not in expected))
        for m in legal - expected:
            dst = (m >> 6) & 63
            if m >> 12 == 3:
                counts['bishop_promotions'] += 1
            elif m >> 12 == 2 and board[dst]:
                counts['knight_capture_promotions'] += 1
            else:
                raise ValueError(f'Unexpected unsupported action {m} in {row[0]} at ply {ply}')
    for group, counts in zip(('recordings', 'fixtures'), stats, strict=True):
        print(group, dict(counts), flush=True)


def inspect_sources():
    pending = [HERE/'rail.cpp', HERE/'rail_choice.cpp']
    checked = set()
    while pending:
        path = pending.pop()
        if path in checked:
            continue
        source = path.read_text()
        source_check(source)
        checked.add(path)
        for name in re.findall(r'^\s*#\s*include\s*"([^"]+)"', source, re.M):
            pending.append((path.parent/name).resolve())
    print('Source files checked', sorted(p.name for p in checked), flush=True)


def executable(name, supplied, folder):
    exe = supplied.resolve() if supplied else folder / name
    if not supplied:
        subprocess.run(['g++', '-std=c++17', '-O3', '-mgeneral-regs-only',
                        HERE/(name+'.cpp'), '-o', exe],
                       env=dict(os.environ, TMPDIR=str(folder)), check=True)
    print(name, code_check(exe), 'native instructions, no x87 or vector registers', flush=True)
    return exe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='?', type=Path, default=ROOT/'results/spectrum/rail')
    parser.add_argument('--binary', type=Path, help='Check the existing observer executable')
    parser.add_argument('--choice', type=Path, help='Check the existing choice training executable')
    parser.add_argument('--games', type=Path, help='Override the results directory games.json')
    parser.add_argument('--code-only', action='store_true')
    parser.add_argument('--training-rows', type=Path, help='Reconstruct both memories from human demonstrations')
    args = parser.parse_args()
    if platform.machine() != 'x86_64':
        parser.error('Requires x86-64 and GNU binutils')
    inspect_sources()
    results = args.results.resolve()
    with tempfile.TemporaryDirectory() as work:
        exe = executable('rail', args.binary, Path(work))
        choice = executable('rail_choice', args.choice, Path(work))
        if args.code_only:
            return
        checkpoint = ECHO/'model.json'
        if sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT:
            raise ValueError('Different Echo checkpoint')
        model = checkpoint_check(checkpoint)
        partition_check(model, args.training_rows)
        if args.training_rows:
            subprocess.run([choice, 'check', results, args.training_rows.resolve(), ECHO],
                           cwd=ROOT, check=True)
        games = args.games.resolve() if args.games else results/'games.json'
        menu_check(exe, results, games, model)


if __name__ == '__main__':
    main()
