"""Incremental memory of winning continuations in king and rook vs king.

Squares run a1=0 ... h8=63. Every position is (white king, rook, black king).
Only the environment calls the defender. The player gets legal chess moves.
"""
import argparse
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
import random

LIMIT = 14
STAGES = (0, 8, 16, 32, 64, 128, 256, 512)
TEST_COUNT = 160
SQ = tuple(range(64))


def square(i):
    return 'abcdefgh'[i % 8]+str(1+i//8)


def distance(i, j):
    return max(abs(i%8-j%8), abs(i//8-j//8))


MOVES = tuple(tuple(j for j in SQ if distance(i, j) == 1) for i in SQ)
EDGE = tuple(min(i%8, i//8, 7-i%8, 7-i//8) for i in SQ)
RAYS = tuple(tuple(tuple((i//8+dy*n)*8+i%8+dx*n for n in range(1, 8)
                         if 0 <= i//8+dy*n < 8 and 0 <= i%8+dx*n < 8)
                   for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))) for i in SQ)


def _sym(i, n):
    x, y = i%8, i//8
    if n & 1:
        x, y = y, x
    return (7-x if n & 2 else x) + 8*(7-y if n & 4 else y)


TRANSFORM = tuple(tuple(_sym(i, n) for i in SQ) for n in range(8))


@lru_cache(240000)
def key(w, r, b):
    """Rotations and reflections are equivalent in this pawnless material."""
    return min((m[w]*64+m[r])*64+m[b] for m in TRANSFORM)


def checked(w, r, b):
    if r%8 == b%8:
        return not (w%8 == b%8 and min(r, b) < w < max(r, b))
    if r//8 == b//8:
        return not (w//8 == b//8 and min(r, b) < w < max(r, b))
    return False


def white(w, r, b):
    for j in MOVES[w]:
        if j != r and distance(j, b) > 1:
            yield j, r, b
    for ray in RAYS[r]:
        for j in ray:
            if j in (w, b):
                break
            yield w, j, b


def black(w, r, b):
    for j in MOVES[b]:
        if distance(j, w) > 1 and (j == r or not checked(w, r, j)):
            yield j


@lru_cache(240000)
def examine(w, r, b):
    """Checkmate, stalemate, rook lost, or the best escape toward the center."""
    options = tuple(black(w, r, b))
    if not options:
        return -1 if checked(w, r, b) else -2
    if r in options:
        return -3
    return max(EDGE[j] for j in options)


def reply(w, r, b, alternative=False):
    options = tuple(black(w, r, b))
    if r in options:
        return r
    if alternative:
        return max(options, key=lambda j: (EDGE[j], -distance(j, r), -key(w, r, j)))
    return max(options, key=lambda j: (EDGE[j], distance(j, w), -key(w, r, j)))


def choose(state, costs, visits, rng=None, *, learned_repeat=0):
    candidates = []
    for nxt in white(*state):
        escape = examine(*nxt)
        if escape == -1:
            return nxt
        if escape < 0:
            continue
        w, r, b = nxt
        # Prioritize known short continuations. Otherwise bring the king close
        # and restrict central escape. Avoid repeating an unsuccessful check.
        heuristic = 5*distance(w, b)+8*escape+int(checked(*nxt))
        learned = costs.get(key(*nxt))
        score = (learned+learned_repeat*visits[nxt] if learned is not None
                 else 50+heuristic+30*visits[nxt])
        candidates.append((score, nxt))
    if not candidates:
        return next(white(*state))
    if rng and len(candidates) > 1 and rng.random() < .18:
        return rng.choice(candidates)[1]
    return min(candidates)[1]


def reserved(state):
    """Keep entire symmetry classes of White-to-move inputs out of training."""
    return key(*state) % 71 == 0


def play(start, costs, rng=None, alternative=False):
    """One episode. Optionally explore during practice. Never modify memory."""
    state = start
    history, moves = [], []
    white_visits, black_visits = Counter(), Counter()
    for _ in range(LIMIT):
        if rng is not None and reserved(state):
            return 'reserved', [], moves
        white_visits[state] += 1
        if white_visits[state] == 3:
            return 'repetition', history, moves
        w, r, b = state
        state = choose(state, costs, black_visits, rng)
        a, c, _ = state
        history.append(key(*state))
        moves.append(square(w)+square(a) if w != a else square(r)+square(c))
        black_visits[state] += 1
        if black_visits[state] == 3:
            return 'repetition', history, moves
        if examine(*state) == -1:
            return 'mate', history, moves
        if examine(*state) == -2:
            return 'stalemate', history, moves
        j = reply(*state, alternative=alternative)
        moves.append(square(b)+square(j))
        if j == c:
            return 'capture', history, moves
        state = a, c, j
    return 'limit', history, moves


def _start(rng, test):
    while True:
        w, r, b = state = tuple(rng.sample(SQ, 3))
        if distance(w, b) > 1 and not checked(w, r, b) and reserved(state) == test:
            return state


def evaluation_set():
    rng, seen = random.Random(927071), set()
    while len(seen) < TEST_COUNT:
        state = _start(rng, True)
        if key(*state) not in seen:
            seen.add(key(*state))
            yield state


@dataclass
class Player:
    games: int = 0
    discarded: int = 0
    costs: dict = field(default_factory=dict)
    other_games: int = 0
    other_discarded: int = 0
    other_costs: dict = field(default_factory=dict)

    def practice(self, alternative=False):
        """Train on the latest game. Only actual mates contribute evidence."""
        if alternative:
            costs = self.other_costs
            rng = random.Random(9172400+self.other_games)
            self.other_games += 1
        else:
            costs = self.costs
            rng = random.Random(8817200+self.games)
            self.games += 1
        outcome, history, _ = play(_start(rng, False), costs, rng, alternative)
        if outcome == 'reserved':
            if alternative:
                self.other_discarded += 1
            else:
                self.discarded += 1
        if outcome == 'mate':
            for distance_left, k in enumerate(reversed(history)):
                costs[k] = min(costs.get(k, LIMIT), distance_left)

    def save(self, path):
        data = dict(format='rook-v1', games=self.games, discarded=self.discarded,
                    costs=sorted(self.costs.items()), other_games=self.other_games,
                    other_discarded=self.other_discarded, other_costs=sorted(self.other_costs.items()))
        path.write_text(json.dumps(data, separators=(',', ':'))+'\n')

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text())
        if data['format'] != 'rook-v1':
            raise ValueError('Unexpected memory format')
        return cls(data['games'], data['discarded'], dict(data['costs']),
                   data['other_games'], data['other_discarded'], dict(data['other_costs']))


def run(player, more=512):
    if player.games != player.other_games:
        raise ValueError('Paired demo requires equal practice counts at entry')
    tests = list(evaluation_set())
    print('Phase 1. Practice against the standard defender. Use this memory against both.')
    target = player.games+more
    points = sorted({player.games, target, *(n for n in STAGES if player.games < n < target)})
    stages, samples = [], []
    for n in points:
        while player.games < n:
            player.practice()
        games = [play(s, player.costs) for s in tests]
        samples.append(games)
        wins = [outcome == 'mate' for outcome, _, _ in games]
        if n == points[0]:
            initial = wins
        other = sum(play(s, player.costs, alternative=True)[0] == 'mate' for s in tests)
        stages.append(dict(games=n, positions=len(player.costs), wins=sum(wins),
                           gained=sum(b and not a for a, b in zip(initial, wins)),
                           lost=sum(a and not b for a, b in zip(initial, wins)),
                           other_wins=other, discarded=player.discarded))
        print(f'{n:6d} games   {len(player.costs):5d} stored   '
              f'{sum(wins):3d}/{len(tests)} mates   changed defender {other:3d}/{len(tests)}',
              flush=True)
    print('Phase 2. Keep the first memory. Practice separately against the changed defender.')
    for stage in stages:
        n = stage['games']
        while player.other_games < n:
            player.practice(alternative=True)
        second = sum(play(s, player.other_costs, alternative=True)[0] == 'mate' for s in tests)
        old = [play(s, player.costs) for s in tests]
        if old != samples[-1]:
            raise AssertionError('Primary replay changed while practicing with second defender')
        retained = sum(outcome == 'mate' for outcome, _, _ in old)
        stage.update(practiced_other_wins=second, retained_wins=retained,
                     other_discarded=player.other_discarded, other_positions=len(player.other_costs))
        print(f'{n:6d} games   {len(player.other_costs):5d} stored   '
              f'{second:3d}/{len(tests)} mates   original defender {retained:3d}/{len(tests)}',
              flush=True)
    # Illustrate the first newly solved start. All scores include every start.
    i = next((j for j in range(len(tests)) if not initial[j] and samples[-1][j][0] == 'mate'), 0)
    for stage, games in zip(stages, samples):
        outcome, _, moves = games[i]
        stage.update(outcome=outcome, moves=moves)
    return dict(limit=LIMIT, starts=len(tests), start=tests[i], stages=stages)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, help='load a prior practice memory')
    parser.add_argument('--games', type=int, default=512, help='additional practice episodes per defender')
    parser.add_argument('--save', type=Path, help='write updated memory here')
    parser.add_argument('--replay', type=Path, help='write scores and one replay per stage')
    args = parser.parse_args()
    if args.games < 0:
        parser.error('Expected a nonnegative practice game count')
    player = Player.load(args.resume) if args.resume else Player()
    record = run(player, args.games)
    if args.replay:
        args.replay.write_text(json.dumps(record, indent=2)+'\n')
    if args.save:
        player.save(args.save)
