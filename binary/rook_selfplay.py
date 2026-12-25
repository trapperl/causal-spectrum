"""Self-play with two learning players in the 14-move rook ending."""
import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import random

import practice_chess as game

SEED = 9739100
CHECK_SEED = 36189259
FORMAT = 'rook-self-v1'


def defend(w, r, b, results, rng):
    """Choose a legal reply. Start like defender A, then use observed outcomes."""
    choices = tuple(game.black(w, r, b))
    if r in choices:
        return r
    if rng and len(choices) > 1 and rng.random() < .18:
        return rng.choice(choices)

    def value(j):
        k = game.key(w, r, j)
        escapes, mates = results.get(k, (0, 0))
        # One neutral prior observation. Prefer continuations that survived.
        evidence = 28*(escapes-mates)//(escapes+mates+1)
        return 16*game.EDGE[j]+game.distance(j, w)+evidence, -k

    return max(choices, key=value)


def episode(start, white, black, rng=None, *, pilot=False):
    """Both policies stay fixed throughout each game. Return their traces."""
    state = tuple(start)
    w_seen, b_seen = Counter(), Counter()
    w_path, b_path, moves = [], [], []
    for _ in range(game.LIMIT):
        if rng is not None and game.reserved(state):
            return 'reserved', [], [], moves
        w_seen[state] += 1
        if w_seen[state] == 3:
            return 'repetition', w_path, b_path, moves
        w, r, b = state
        # A remembered short mate can depend on an opponent error. Do not
        # let its low stored cost attract White back into a failed loop.
        state = game.choose(state, white, b_seen, rng, learned_repeat=0 if pilot else 120)
        a, c, _ = state
        w_path.append(game.key(*state))
        src, dst = (w, a) if w != a else (r, c)
        moves.append(game.square(src)+game.square(dst))
        b_seen[state] += 1
        if b_seen[state] == 3:
            return 'repetition', w_path, b_path, moves
        check = game.examine(*state)
        if check in (-1, -2):
            return ('mate' if check == -1 else 'stalemate'), w_path, b_path, moves
        # White explores. Black now uses its best known defense every time.
        j = defend(a, c, b, black, rng if pilot else None)
        moves.append(game.square(b)+game.square(j))
        if j == c:
            return 'capture', w_path, b_path, moves
        state = a, c, j
        if not game.reserved(state):
            b_path.append(game.key(*state))
    return 'limit', w_path, b_path, moves


@dataclass
class Player:
    """Two separate memories. A draw or survival to the deadline rewards Black."""
    games: int = 0
    discarded: int = 0
    white: dict = field(default_factory=dict)
    black: dict = field(default_factory=dict)

    pilot: bool = False

    def train(self, count):
        if type(count) is not int or count < 0:
            raise ValueError('Expected a nonnegative episode count')
        for _ in range(count):
            rng = random.Random(SEED+self.games)
            start = game._start(rng, False)
            result, w_path, b_path, _ = episode(start, self.white, self.black, rng, pilot=self.pilot)
            self.games += 1
            if result == 'reserved':
                self.discarded += 1
                continue
            if result == 'mate':
                for cost, k in enumerate(reversed(w_path)):
                    self.white[k] = min(self.white.get(k, game.LIMIT), cost)
            for k in b_path:
                self.black.setdefault(k, [0, 0])[int(result == 'mate')] += 1
        return self.games

    def play(self, start, white_learning=True, black_learning=True):
        result, _, _, moves = episode(start, self.white if white_learning else {},
                                      self.black if black_learning else {}, pilot=self.pilot)
        return dict(outcome=result, moves=moves)

    def report(self, starts=None):
        """All three evaluation games per held-out start have updates disabled."""
        w = b = both = 0
        for start in (game.evaluation_set() if starts is None else starts):
            w += self.play(start, True, False)['outcome'] == 'mate'
            b += self.play(start, False, True)['outcome'] != 'mate'
            both += self.play(start)['outcome'] == 'mate'
        return dict(games=self.games, discarded=self.discarded,
                    white_positions=len(self.white), black_positions=len(self.black),
                    white_wins=w, black_defenses=b, joint_wins=both)

    def snapshot(self):
        return dict(format=FORMAT, games=self.games, discarded=self.discarded,
                    white=[[k, v] for k, v in sorted(self.white.items())],
                    black=[[k, list(v)] for k, v in sorted(self.black.items())])

    @classmethod
    def restore(cls, data):
        if data['format'] != FORMAT:
            raise ValueError('Unexpected self-play format')
        return cls(data['games'], data['discarded'], dict(data['white']),
                   {k: list(v) for k, v in data['black']})


def additional_starts():
    """A second evaluation sample. Exclude all symmetry classes used by the lab."""
    seen = {game.key(*state) for state in game.evaluation_set()}
    rng = random.Random(CHECK_SEED)
    # Enumerate the 152 remaining reserved symmetry classes without replacement.
    # Randomize orientation because an otherwise tied move can depend on square order.
    for code in range(0, 64**3, 71):
        w, r, b = state = (code >> 12, (code >> 6)&63, code&63)
        if (code in seen or len(set(state)) != 3 or game.distance(w,b) <= 1 or
                game.checked(*state) or game.key(*state) != code):
            continue
        transform = rng.choice(game.TRANSFORM)
        yield tuple(transform[x] for x in state)


def run(player, more):
    if more < 0:
        raise ValueError('Expected nonnegative additional episodes')
    target = player.games+more
    points = sorted({player.games, target, *(n for n in game.STAGES if player.games < n < target)})
    rows = []
    for n in points:
        player.train(n-player.games)
        s = player.report()
        rows.append(s)
        print(f"{n:6d} episodes   White vs frozen {s['white_wins']:3d}   "
              f"Black defenses vs frozen {s['black_defenses']:3d}   "
              f"White vs current {s['joint_wins']:3d}   discarded {s['discarded']}", flush=True)
    result = dict(seed=SEED, limit=game.LIMIT, starts=game.TEST_COUNT, stages=rows)
    if not player.pilot:
        starts = list(additional_starts())
        result.update(check_seed=CHECK_SEED, check_count=len(starts), check_baseline=Player().report(starts),
                      check_final=player.report(starts))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=int, default=512, help='additional self-play episodes')
    parser.add_argument('--resume', type=Path, help='resume a self-play memory')
    parser.add_argument('--save', type=Path, help='write both memories to one file')
    parser.add_argument('--scores', type=Path, help='write three held-out scores at each checkpoint')
    parser.add_argument('--pilot', action='store_true', help='replay initial two-explorer pilot')
    args = parser.parse_args()
    if args.pilot and (args.resume or args.save):
        parser.error('Pilot supports scoring from scratch only')
    if args.games < 0:
        parser.error('Expected nonnegative additional episodes')
    pair = Player.restore(json.loads(args.resume.read_text())) if args.resume else Player(pilot=args.pilot)
    record = run(pair, args.games)
    if args.save:
        args.save.write_text(json.dumps(pair.snapshot(), separators=(',', ':'))+'\n')
    if args.scores:
        args.scores.write_text(json.dumps(record, indent=2)+'\n')
