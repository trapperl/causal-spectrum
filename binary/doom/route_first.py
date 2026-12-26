"""First version, kept because it is the one that finished Hangar. See route.py for the latest.

Follow remembered routes by sight. Integers only, no gradients.

A place is a moment in a successful run. It is recognized from the current picture and from
where the last few moments placed the player, so two spots that look alike stay separate when
different histories lead to them. Three rules act on that memory.

1. Place: extend the previous estimate along the remembered run and compare fine pictures.
2. Trust: a link loses trust each time following it fails to bring the next remembered view.
3. Recovery: an escape maneuver always finishes before the route is trusted again.
"""
from collections import Counter, deque
from random import Random

import numpy as np

from .stream import packets

ROWS, COLS, SHIFT = 20, 40, 8                # 8 x 8 pixel blocks above the weapon and status bar
TURNS = {"TURN_LEFT", "TURN_RIGHT"}


def sketch(frame):
    """Block brightness relative to the view, as int16."""
    rgb = frame[:ROWS * 8].astype(np.int32)
    light = (rgb[:, :, 0] + 2 * rgb[:, :, 1] + rgb[:, :, 2]) >> 2
    blocks = light.reshape(ROWS, 8, COLS, 8).sum(axis=(1, 3), dtype=np.int32) >> 6
    return (blocks - int(blocks.sum()) // blocks.size).astype(np.int16)


class Memory:
    """Pictures and buttons of runs that reached the exit."""

    def __init__(self, runs):
        views, self.moves, self.run, self.last = [], [], [], []
        for r, run in enumerate(runs):
            first = len(self.moves)
            for view, move in run:
                views.append(view)
                self.moves.append(move)
                self.run.append(r)
            self.last += [len(self.moves) - 1] * (len(self.moves) - first)
        self.views = np.stack(views)
        self.starts = [i for i, r in enumerate(self.run) if not i or self.run[i - 1] != r]

    @classmethod
    def load(cls, paths):
        runs = []
        for path in paths:
            run, end = [], None
            for _, (frame, _pcm), move, end in packets(path):
                run.append((sketch(frame), move))
            if end != "exit":
                raise ValueError("Only runs that reached the exit can teach a route")
            runs.append(run)
        return cls(runs)

    def compare(self, now, ids):
        """Best mean difference (1/16 brightness) and sideways offset in blocks for each place."""
        best = np.full(len(ids), 1 << 30, dtype=np.int64)
        offset = np.zeros(len(ids), dtype=np.int64)
        for s in sorted(range(-SHIFT, SHIFT + 1), key=abs):
            a = now[:, max(0, s):COLS + min(0, s)]
            b = self.views[ids][:, :, max(0, -s):COLS - max(0, s)]
            gap = np.abs(b - a).sum(axis=(1, 2), dtype=np.int64) * 16 // a.size + 6 * abs(s)
            better = gap < best
            best[better], offset[better] = gap[better], s
        return best, offset                  # positive: the scene sits further right than remembered


class Follower:
    def __init__(self, memory, seed, trust=True, persist=True, history=True):
        self.m, self.rng = memory, Random(seed)
        self.trust, self.persist, self.history = trust, persist, history
        self.at, self.best, self.idle, self.lost = None, -1, 0, 0
        self.doubt, self.queue, self.tries = Counter(), deque(), 0
        self.used = Counter()

    def locate(self, now):
        n = len(self.m.moves)
        near = self.at is not None and self.history
        if near:
            lo = max(self.at - 6, 0)
            ids = np.array([i for i in range(lo, min(self.at + 11, n)) if self.m.run[i] == self.m.run[self.at]])
        else:
            ids = np.arange(n)
        gap, offset = self.m.compare(now, ids)
        cost = gap.copy()
        if near:                              # expect to have moved one moment along the run
            cost += 5 * np.abs(ids - self.at - 1)
        if self.trust:
            cost += np.array([25 * min(self.doubt[int(i)], 8) for i in ids])
        k = int(cost.argmin())
        return int(ids[k]), int(gap[k]), int(offset[k])

    def escape(self):
        """A short maneuver to reach a different view: back off, sidestep or turn, then try a door."""
        r, self.tries = self.rng, self.tries + 1
        side = r.choice(("MOVE_LEFT", "MOVE_RIGHT"))
        turn = r.choice(("TURN_LEFT", "TURN_RIGHT"))
        plans = [[("USE",), (), ("MOVE_FORWARD",)] + [("MOVE_FORWARD",)] * 3,
                 [("ATTACK",)] * 4 + [("MOVE_FORWARD", side)] * 4,
                 [("MOVE_BACKWARD",)] * 3 + [(side,)] * 4 + [("MOVE_FORWARD",)] * 4,
                 [(turn,)] * r.randint(2, 6) + [("MOVE_FORWARD",)] * r.randint(4, 9)]
        plan = plans[(self.tries - 1) % len(plans)]
        self.queue = deque(plan if self.persist else plan[:1])

    def choose(self, obs, previous):
        now = sketch(obs[0])
        if self.queue:
            move = tuple(sorted(self.queue.popleft()))
            self.used["recovery"] += 1
            if not self.queue:
                self.at = None if self.tries % 3 == 0 else self.at
                self.idle = 0
            return move, dict(policy="recovery", place=self.at)
        i, gap, offset = self.locate(now)
        self.lost = self.lost + 1 if gap > 260 else 0
        if self.at is not None and self.m.run[i] == self.m.run[self.at] and i <= self.best:
            self.idle += 1
        else:
            self.idle, self.best, self.tries = 0, i, max(0, self.tries - 1)
        if self.at is None:
            self.best = i
        self.at = i
        if self.idle > 14 or self.lost > 8:
            for j in range(max(0, i - 2), i + 3):
                self.doubt[j] += 1
            self.lost = self.idle = 0
            self.best = -1 if self.lost else self.best
            self.escape()
            return self.choose(obs, previous)
        move = set(self.m.moves[i])
        if abs(offset) >= 3:                  # face the way the remembered player faced
            move -= TURNS
            move.add("TURN_RIGHT" if offset > 0 else "TURN_LEFT")
        elif move & TURNS and abs(offset) >= 2 and ("TURN_RIGHT" in move) != (offset > 0):
            move -= TURNS
        if self.idle > 5 and any("USE" in m for m in self.m.moves[max(0, i - 12):i + 13]):
            move = ({"USE"} if self.idle % 3 == 0 else {"MOVE_FORWARD"}) | (move & TURNS)
        self.used["route"] += 1
        return tuple(sorted(move)), dict(policy="route", place=i, gap=gap, offset=offset)
