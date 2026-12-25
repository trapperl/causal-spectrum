"""Infer a defender from public replies, with no access to the opponent or clock."""
from dataclasses import dataclass, field
import json
from pathlib import Path

import practice_chess as chess

FORMAT = 'rook-switch-v1'
FREEZE = 512
CAPACITY = 8
THRESHOLD = 2
CONFIRM = 9
MAX_GAMES = 4_000_000_000


def comparisons(state, dest):
    """Feature signs of the played reply relative to every legal alternative."""
    w, r, b = state
    options = tuple(chess.black(w, r, b))
    if dest not in options:
        raise ValueError('Illegal reply')
    if dest == r or len(options) < 2:
        return ()

    def features(j):
        return (chess.EDGE[j], chess.distance(j, w), chess.distance(j, r),
                chess.key(w, r, j))

    chosen = features(dest)
    codes = set()
    for j in options:
        if j == dest:
            continue
        code = 0
        for a, other in zip(chosen, features(j)):
            code = code*3 + 1 + (a > other) - (a < other)
        if code != 40:
            codes.add(code)
    return tuple(sorted(codes))


@dataclass
class Profile:
    counts: list = field(default_factory=lambda: [0]*81)
    costs: dict = field(default_factory=dict)
    games: int = 0

    def conflicts(self, codes):
        """One vote per reply, even when several alternatives contradict it."""
        return any(self.counts[80-i]+1 >= 4*(self.counts[i]+1) for i in codes)

    def learn(self, comparisons, history, won):
        if self.games >= FREEZE:
            return
        self.games += 1
        for codes in comparisons:
            for i in codes:
                self.counts[i] += 1
        if won:
            for cost, k in enumerate(reversed(history)):
                self.costs[k] = min(self.costs.get(k, chess.LIMIT), cost)

    def snapshot(self):
        return dict(counts=self.counts.copy(), costs=sorted(self.costs.items()), games=self.games)


@dataclass
class Player:
    profiles: list = field(default_factory=lambda: [Profile()])
    active: int = 0
    games: int = 0
    doubts: list = field(default_factory=lambda: [0])

    def snapshot(self):
        return dict(format=FORMAT, active=self.active, games=self.games, doubts=self.doubts.copy(),
                    profiles=[p.snapshot() for p in self.profiles])

    def dumps(self):
        return json.dumps(self.snapshot(), separators=(',', ':')).encode()

    @classmethod
    def loads(cls, raw):
        try:
            return cls._decode(json.loads(raw))
        except (KeyError, TypeError) as exc:
            raise ValueError('Invalid memory') from exc

    @classmethod
    def _decode(cls, data):
        if data['format'] != FORMAT:
            raise ValueError('Unknown memory format')
        def natural(x, bound):
            return type(x) is int and 0 <= x <= bound
        entries = data['profiles']
        if (not isinstance(entries, list) or not isinstance(data['doubts'], list)
                or not 1 <= len(entries) <= CAPACITY or not natural(data['active'], len(entries)-1)
                or not natural(data['games'], MAX_GAMES)
                or len(data['doubts']) != len(entries)
                or any(not natural(x, CONFIRM) for x in data['doubts'])):
            raise ValueError('Invalid profile selection')
        profiles = []
        for p in entries:
            if (not isinstance(p['counts'], list) or not isinstance(p['costs'], list)
                    or any(not isinstance(row, list) or len(row) != 2 for row in p['costs'])):
                raise ValueError('Invalid profile')
            costs = dict(p['costs'])
            if (not natural(p['games'], FREEZE) or len(p['counts']) != 81
                    or any(not natural(x, chess.LIMIT*p['games']) for x in p['counts'])
                    or len(costs) != len(p['costs']) or len(costs) > chess.LIMIT*p['games']
                    or any(not natural(k, 64**3-1) or not natural(v, chess.LIMIT-1)
                           for k, v in costs.items())):
                raise ValueError('Invalid learned table')
            profiles.append(Profile(p['counts'], costs, p['games']))
        return cls(profiles, data['active'], data['games'], data['doubts'])

    @classmethod
    def load(cls, path):
        return cls.loads(Path(path).read_bytes())


class Game:
    """A move can change the provisional decision but only finish() writes."""
    def __init__(self, player):
        self.player = player
        self.evidence = []
        self.seen = set()
        self.strikes = [0]*len(player.profiles)
        self.choice = player.active

    def observe(self, state, dest):
        event = (*state, dest)
        if event in self.seen:
            return self.choice
        codes = comparisons(state, dest)
        self.seen.add(event)
        self.evidence.append(codes)
        for i, profile in enumerate(self.player.profiles):
            self.strikes[i] += int(profile.conflicts(codes))
        active = self.player.active
        # Keep a plausible incumbent. After one contradiction, abstain from
        # using learned moves. Returning or opening a slot requires evidence.
        if not self.strikes[active]:
            self.choice = active
        else:
            self.choice = None
            survivors = [i for i, n in enumerate(self.strikes) if n < THRESHOLD]
            if not survivors and len(self.strikes) < CAPACITY:
                self.choice = len(self.strikes)
            elif len(survivors) == 1 and self.strikes[survivors[0]] == 0:
                self.choice = survivors[0]
        return self.choice

    def costs(self):
        if self.choice is None or self.choice == len(self.strikes):
            return {}
        return self.player.profiles[self.choice].costs

    def finish(self, history, outcome):
        """White sees one opponent per game. Never consolidate a reserved episode."""
        p = self.player
        if p.games >= MAX_GAMES:
            raise ValueError('Episode limit reached')
        p.games += 1
        if outcome == 'reserved' or (not any(self.evidence) and p.doubts[p.active]):
            return
        # Bounded cumulative evidence. A single odd game cannot change identity.
        for i, n in enumerate(self.strikes):
            change = -2 if n == 0 else (1 if n == 1 else 3)
            p.doubts[i] = max(0, min(CONFIRM, p.doubts[i] + change))
        if p.doubts[p.active]:
            plausible = [i for i, d in enumerate(p.doubts) if d < CONFIRM]
            if not plausible and len(p.profiles) < CAPACITY:
                p.active = len(p.profiles)
                p.profiles.append(Profile())
            elif len(plausible) == 1 and p.doubts[plausible[0]] == 0:
                p.active = plausible[0]
            else:
                return
        p.doubts = [0]*len(p.profiles)
        p.profiles[p.active].learn(self.evidence, history, outcome == 'mate')
