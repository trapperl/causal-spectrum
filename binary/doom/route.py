"""Follow remembered routes by sight. Integers only, no gradients.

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

ROWS, COLS, SHIFT = 10, 40, 8                # blocks 8 wide and 16 high, above the status bar
TURNS = {"TURN_LEFT", "TURN_RIGHT"}


def sketch(frame):
    """Block brightness relative to the view, as int16."""
    rgb = frame[:ROWS * 16].astype(np.int32)
    light = (rgb[:, :, 0] + 2 * rgb[:, :, 1] + rgb[:, :, 2]) >> 2
    blocks = light.reshape(ROWS, 16, COLS, 8).sum(axis=(1, 3), dtype=np.int32) >> 7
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
    FAR, JUMP = 170, 700                      # an unfamiliar view, and the evidence needed to change one's mind

    def __init__(self, memory, seed, trust=True, persist=True, history=True, pursue=True, bump=True, fight=True, steady=2):
        self.m, self.rng = memory, Random(seed)
        self.steady, self.drift = steady, 0            # looks in a row that must agree before steering
        self.pursue, self.bump, self.fight = pursue, bump, fight
        self.before, self.red, self.blocked, self.alert, self.calm = None, None, 0, 0, 0
        self.trust, self.persist, self.history = trust, persist, history
        n = len(memory.moves)
        self.ids = np.arange(n)
        self.belief = np.full(n, self.JUMP, dtype=np.int64)
        self.belief[memory.starts] = 0
        self.doubt = np.zeros(n, dtype=np.int64)
        self.edge = np.zeros((3, n), dtype=bool)   # places with no predecessor 1, 2 or 3 moments earlier in the same run
        run = np.array(memory.run)
        for d in (1, 2, 3):
            self.edge[d - 1] = np.concatenate([np.ones(d, bool), run[d:] != run[:-d]])
        self.top, self.since, self.lost, self.tries = {}, 0, 0, 0
        self.queue, self.plan = deque(), ""
        self.used = Counter()

    def locate(self, now):
        """Evidence for every place: today's picture plus the cheapest history leading there."""
        gap, offset = self.m.compare(now, self.ids)
        if self.history and self.before is None:         # first look: at a start, nothing has moved yet
            self.belief = total = self.belief + gap
        elif self.history:
            b = self.belief
            came = np.minimum(b + 12, int(b.min()) + self.JUMP)      # stayed, or somewhere else entirely
            for d, price in ((1, 0), (2, 6), (3, 16)):
                step = np.roll(b, d) + price
                step[self.edge[d - 1]] = 1 << 40
                came = np.minimum(came, step)
            self.belief = came - int(came.min()) + gap
            total = self.belief
        else:
            total = gap
        if self.trust:
            total = total + 60 * np.minimum(self.doubt, 6)
        k = int(total.argmin())
        return k, int(gap[k]), int(offset[k])

    def escape(self):
        """Back off, sidestep, shoot or try a door. Later tries go further."""
        r, self.tries = self.rng, self.tries + 1
        side, turn = r.choice(("MOVE_LEFT", "MOVE_RIGHT")), r.choice(("TURN_LEFT", "TURN_RIGHT"))
        plans = [[("USE",), (), ("USE",)] + [("MOVE_FORWARD",)] * 5,
                 [("ATTACK",)] * 5 + [("MOVE_FORWARD", side)] * 4,
                 [("MOVE_BACKWARD",)] * 4 + [(side,)] * 4 + [("MOVE_FORWARD",)] * 3,
                 [(turn,)] * r.randint(3, 9) + [("MOVE_FORWARD",)] * r.randint(5, 14)]
        plan = plans[(self.tries - 1) % len(plans)]
        self.queue = deque(plan if self.persist else plan[:1])

    def react(self, frame, now, previous):
        """Reflexes from the last two pictures: shoot at what moves when hurt, slide off a wall."""
        red = int(frame[:160, :, 0].astype(np.int64).sum() - frame[:160, :, 1].astype(np.int64).sum()) // 51200
        change = None if self.before is None else np.abs(now - self.before)
        hurt = self.red is not None and red - self.red > 12
        self.before, self.red = now, red
        if hurt and self.fight and self.calm == 0:
            self.alert, self.calm = 14, 30
        self.calm = max(0, self.calm - 1)
        if change is None:
            return None
        if self.alert:
            self.alert -= 1
            if previous:                                 # the view moved because we did, so stand still and look
                return ()
            part = change[2:8]
            heat = np.where(part > 12, part, 0).sum(axis=0)
            if int(heat.sum()) < 40:
                return () if self.alert > 9 else None
            side = int((heat * np.arange(COLS)).sum() // heat.sum()) - COLS // 2
            if abs(side) <= 3:
                return ("ATTACK",)
            return ("TURN_RIGHT",) if side > 0 else ("TURN_LEFT",)
        still = ("MOVE_FORWARD" in previous and not TURNS & set(previous)
                 and int(change.sum(dtype=np.int64))*16 < 24*change.size)
        self.blocked = self.blocked + 1 if still else 0
        if self.bump and self.blocked >= 3 and not self.queue:
            self.blocked = 0
            side = self.rng.choice(("MOVE_LEFT", "MOVE_RIGHT"))
            self.queue = deque([("USE",)] + [("MOVE_FORWARD", side)] * 5)
        return None

    def ahead(self, now, i):
        """Sideways offset of the farthest remembered view ahead that is still recognizable."""
        ids = np.array([k for k in range(i + 3, min(i + 13, self.m.last[i] + 1))])
        if not len(ids):
            return None
        gap, offset = self.m.compare(now, ids)
        good = np.nonzero(gap < self.FAR)[0]
        return int(offset[good[-1]]) if len(good) else None

    def choose(self, obs, previous):
        now = sketch(obs[0])
        i, gap, offset = self.locate(now)
        r = self.m.run[i]
        if i > self.top.get(r, -1):
            self.top = {r: i}
            self.since = 0
        else:
            self.since += 1
        self.lost = self.lost + 1 if gap > self.FAR else 0
        note = dict(place=i, gap=gap, offset=offset)
        reflex = self.react(obs[0], now, previous)
        if reflex is not None:
            self.used["fight"] += 1
            return reflex, dict(policy="fight", **note)
        if not self.queue and self.since > 24:
            self.doubt[max(0, i - 3):i + 4] += 1
            self.escape()
            self.since, self.top = 0, {}
        elif not self.queue and self.lost > 6:           # nothing looks familiar: turn until something does
            self.lost, self.tries = 0, self.tries + 1
            turn = self.rng.choice(("TURN_LEFT", "TURN_RIGHT"))
            self.queue = deque([(turn,)] * 26 + [("MOVE_FORWARD",)] * self.rng.randint(4, 10))
            self.plan = "look"
        if self.queue and self.plan == "look" and gap < self.FAR - 40:
            self.queue.clear()                           # recognized a place, so stop looking around
        if self.queue:
            self.used["recovery"] += 1
            move = tuple(sorted(self.queue.popleft()))
            if not self.queue:
                self.plan = ""
            return move, dict(policy="recovery", **note)
        self.plan = ""
        move = set(self.m.moves[i])
        if self.pursue and gap > 60:                     # off the remembered line: walk toward the view ahead
            side = self.ahead(now, i)
            if side is not None:
                move = {"MOVE_FORWARD"} | (move & {"ATTACK", "USE"})
                offset = side if abs(side) >= 3 else 0
        # One tap turns about 3.5 blocks, so smaller errors, or ones seen once, are left alone.
        way = (offset > 0) - (offset < 0) if abs(offset) >= (3 if self.steady else 2) else 0
        self.drift = self.drift + way if way and way * self.drift >= 0 else way
        if way and abs(self.drift) >= self.steady:
            move = (move - TURNS) | {"TURN_RIGHT" if way > 0 else "TURN_LEFT"}
            self.drift = 0
        if self.since > 8 and any("USE" in m for m in self.m.moves[max(0, i - 12):i + 13]):
            move = ({"USE"} if self.since % 3 == 0 else {"MOVE_FORWARD"}) | (move & TURNS)
        self.used["route"] += 1
        return tuple(sorted(move)), dict(policy="route", **note)
