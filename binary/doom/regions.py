"""Episode-local spatial abstraction from odometry, views and sound.

Heading selects an exemplar inside a region. Turning in place can therefore
add evidence without creating a new graph node. Region labels describe the
observed traversal and responses to USE. They are estimates, not map labels.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from .spatial import gap, turn_gap


@dataclass
class Region:
    x: int
    y: int
    views: dict = field(default_factory=dict)
    footprint: set = field(default_factory=set)
    door: bool = False

    def remember(self, x, y, heading, image, audio, before):
        # Keep the first and most recent view in each of 16 heading bins.
        # Revisiting under a flash cannot erase the initial exemplar.
        sector = ((heading + 8) // 16) % 16
        sample = (heading, image, audio, before)
        first = self.views.get(sector, (sample,))[0]
        self.views[sector] = (first, sample)
        self.footprint.add(((x-self.x)//8, (y-self.y)//8))

    def kind(self):
        if self.door:
            return "doorway"
        n = len(self.footprint)
        if n < 5:
            return "unknown"
        # Scaled covariance of distinct visited cells. A thin passage has
        # small determinant compared with squared trace, in any orientation.
        xs, ys = zip(*self.footprint)
        sx, sy = sum(xs), sum(ys)
        xx = n*sum(x*x for x in xs)-sx*sx
        yy = n*sum(y*y for y in ys)-sy*sy
        xy = n*sum(x*y for x, y in self.footprint)-sx*sy
        trace = xx + yy
        if trace < 4*n*n:
            return "unknown"
        return "corridor" if 9*(xx*yy - xy*xy) <= trace*trace else "room"

    def score(self, distance, heading, image, audio, before):
        # Near the center, returning from an unseen angle can teach a new
        # view. Farther out require a textured match and a similar arrival.
        best = 12 if distance <= 36 else None
        sector = ((heading+8)//16) % 16
        for k in (sector, (sector-1) % 16, (sector+1) % 16):
            for direction, view, cue, prev in self.views.get(k, ()):
                angle = turn_gap(direction, heading)
                if angle > 20:
                    continue
                error = gap(view, image)
                if error > 10:
                    continue
                approach = gap(prev, before) if prev is not None and before is not None else 12
                if distance > 56 and (error > 5 or approach > 8 or int(np.ptp(image[0])) < 20):
                    continue
                sound = sum(abs(a-b) for a, b in zip(audio, cue))
                cost = error + angle//4 + min(4, approach//3) + sound//2
                best = cost if best is None else min(best, cost)
        return best


class Regions:
    def __init__(self):
        self.regions = []
        self.cells = defaultdict(list)
        self.edges = defaultdict(Counter)
        self.departures = defaultdict(Counter)
        self.current = -1
        self.revisits = 0
        self.last = self.use = None
        self.held = False

    def __len__(self):
        return len(self.regions)

    def kind(self, index):
        return self.regions[index].kind()

    def _locate(self, x, y, heading, image, audio):
        stay = False
        if self.current >= 0:
            old = self.regions[self.current]
            # Hysteresis near the last anchor. A confirmed threshold has a
            # smaller footprint so crossing it leads to another region.
            distance_now = abs(x-old.x)+abs(y-old.y)
            if distance_now <= (36 if old.door else 44):
                return self.current
            stay = not old.door and distance_now <= 72
        best = None
        for a in range(x//96-1, x//96+2):
            for b in range(y//96-1, y//96+2):
                for i in self.cells.get((a, b), ()):
                    region = self.regions[i]
                    distance = abs(x-region.x)+abs(y-region.y)
                    if i == self.current or distance > (36 if region.door else 88):
                        continue
                    if stay and distance + 16 > distance_now:
                        continue
                    err = region.score(distance, heading, image, audio, self.last[3])
                    if err is not None:
                        score = (distance+3*err, i)
                        if best is None or score < best:
                            best = score
        if best is not None:
            self.revisits += 1
            return best[1]
        if stay:
            return self.current
        self.cells[x//96, y//96].append(len(self.regions))
        self.regions.append(Region(x, y))
        return len(self.regions)-1

    def _response(self, x, y, heading, image, audio, buttons):
        # A USE press alone says little. Look for a localized visual change
        # and a sound response, or strong motion in the center when muted.
        pressed = "USE" in buttons
        if pressed and not self.held and self.last is not None:
            self.use = (self.current, self.last, 5)
        self.held = pressed
        if self.use is None:
            return
        i, old, left = self.use
        u, v, direction, view, cue = old
        self.use = None
        if (abs(x-u)+abs(y-v) > 24 or turn_gap(direction, heading) > 6
                or "ATTACK" in buttons):
            return
        delta = np.abs(image[0]-view[0]).reshape(8, 16)
        center = int(delta[:, 4:12].sum())//64
        border = (int(delta[:, :4].sum())+int(delta[:, 12:].sum()))//64
        heard = audio[0] and (max(audio[1:3]) > max(cue[1:3]) or audio[4] == 2)
        if center >= border + (6 if heard else 16):
            self.regions[i].door = True
        elif left > 1:
            self.use = (i, old, left-1)

    def update(self, pose, image, audio, previous):
        """Read a pre-action observation and controls just executed. Return a region ID."""
        x, y, heading = int(pose.x), int(pose.y), int(pose.heading) % 256
        image = np.array(image, dtype=np.int16, copy=True)
        audio, previous = tuple(map(int, audio)), tuple(previous)
        self._response(x, y, heading, image, audio, previous)
        i = self._locate(x, y, heading, image, audio)
        if self.current >= 0 and i != self.current and previous:
            self.edges[self.current][i, previous] += 1
            self.departures[self.current, i, previous][self.last[2]] += 1
        before = self.last[3] if self.last is not None else None
        self.regions[i].remember(x, y, heading, image, audio, before)
        self.current = i
        self.last = (x, y, heading, image, audio)
        return i

    def plan(self, start, goals, avoid=()):
        """Route to a reachable goal via witnessed crossings. No implied reverse links."""
        if start in goals or not goals:
            return None
        seen = {start, *avoid}
        todo = deque([(start, None)])
        while todo:
            here, first = todo.popleft()
            for (dest, move), _ in self.edges.get(here, Counter()).most_common():
                if dest in seen:
                    continue
                seen.add(dest)
                if first is None:
                    action = move
                    if start == self.current:
                        directions = self.departures[start, dest, move]
                        current = self.last[2]
                        angle = min(directions, key=lambda h: (turn_gap(h, current), -directions[h]))
                        delta = (angle-current+128) % 256-128
                        if abs(delta) > 12:
                            action = ("TURN_LEFT",) if delta < 0 else ("TURN_RIGHT",)
                else:
                    action = first
                if dest in goals:
                    return action, dest
                todo.append((dest, action))
        return None
