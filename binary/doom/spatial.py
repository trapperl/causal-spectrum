"""An episode-local, directed graph of landmarks. No simulator access."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .odometry import Odometry


def turn_gap(a, b):
    return abs((a - b + 128) % 256 - 128)


def gap(a, b):
    return int(np.minimum(np.abs(a - b), 48).sum()) // a.size


@dataclass
class Place:
    x: int
    y: int
    heading: int
    image: np.ndarray
    last: int
    visits: int = 0
    progress: int = -1


class MentalMap:
    """Fast sensory updates and a slower search over actual traversals.

    A node represents a view with a facing direction. Contradictory outcomes
    of the same action can separate visually indistinguishable arrivals.
    """

    def __init__(self):
        self.pose = Odometry()
        self.places = []
        self.cells = defaultdict(list)
        self.edges = defaultdict(Counter)
        self.departures = defaultdict(Counter)
        self.outcomes = defaultdict(dict)
        self.variants = {}
        self.arrival = None
        self.node = self.goal = -1
        self.tick = self.closures = self.splits = self.searches = 0
        self.hop = None
        self.loop = False
        self.recent = deque(maxlen=96)
        self.previous_visual = None
        self.prior = {}
        self.cooldown = 0
        self.last_change = 0

    def _new(self, image):
        p = self.pose
        i = len(self.places)
        self.cells[p.x // 64, p.y // 64].append(i)
        self.places.append(Place(p.x, p.y, p.heading, image, self.tick))
        self.prior[i] = self.previous_visual
        return i

    def _nearby(self, image):
        p = self.pose
        if self.node >= 0:
            old = self.places[self.node]
            if (abs(old.x-p.x) + abs(old.y-p.y) < 22 and
                    turn_gap(old.heading, p.heading) < 9 and gap(old.image, image) <= 6):
                return self.node
        best = None
        # Limit work even in long games with many small changes at one spot.
        for a in range(p.x//64-1, p.x//64+2):
            for b in range(p.y//64-1, p.y//64+2):
                ids = self.cells.get((a, b), ())
                for i in (ids if len(ids) <= 48 else ids[:16]+ids[-32:]):
                    spot = self.places[i]
                    dist = abs(spot.x-p.x) + abs(spot.y-p.y)
                    angle = turn_gap(spot.heading, p.heading)
                    if dist > 56 or angle > 12 or i == self.node:
                        continue
                    error = gap(spot.image, image)
                    if error > 4:
                        continue
                    if dist > 24 or angle > 7:
                        # Blank walls and isolated lookalikes cannot move the map.
                        prior = self.prior[i]
                        if (prior is None or self.previous_visual is None
                                or int(np.ptp(image[0])) < 20
                                or gap(prior, self.previous_visual) > 5):
                            continue
                    score = (8*error + dist + 2*angle, i)
                    if best is None or score < best:
                        best = score
        return self._new(image) if best is None else best[1]

    def _learn(self, source, incoming, action, image, audio):
        # Keep the first observed successor for each arrival. Only split when
        # different histories show a repeatedly distinct response to one action.
        key = (source, action)
        histories = self.outcomes[key]
        if incoming not in histories:
            histories[incoming] = [image, audio, 1]
            return
        ref, sound, count = histories[incoming]
        if gap(ref, image) > 5 or sum(abs(a-b) for a, b in zip(sound, audio)) > 4:
            histories[incoming] = [image, audio, 1]
            return
        histories[incoming][2] += 1
        if count != 1 or incoming is None or (source, incoming) in self.variants:
            return
        for other, (alt, cue, support) in histories.items():
            if (other != incoming and support >= 2 and
                    (gap(ref, alt) >= 12 or sum(abs(a-b) for a, b in zip(sound, cue)) >= 7)):
                # A contextual variant shares geometry but has separate links.
                base = self.places[source]
                variant = len(self.places)
                self.variants[source, incoming] = variant
                self.places.append(Place(base.x, base.y, base.heading, base.image, self.tick))
                before, via = incoming
                arrivals = self.edges[before].pop((source, via), 0)
                if arrivals:
                    self.edges[before][variant, via] += arrivals
                    for (src, _), counts in self.departures.items():
                        if src == before and (source, via) in counts:
                            counts[variant, via] += counts.pop((source, via))
                for edge, n in self.departures.pop((source, incoming), {}).items():
                    moved = min(n, self.edges[source][edge])
                    if moved:
                        self.edges[variant][edge] += moved
                        self.departures[variant, incoming][edge] += moved
                        self.edges[source][edge] -= moved
                        if not self.edges[source][edge]:
                            del self.edges[source][edge]
                self.splits += 1
                break

    def update(self, rgb, image, audio, previous, index, verified):
        self.tick += 1
        self.pose.update(rgb, previous)
        self.loop = False
        source = self.node
        target = self._nearby(image)
        incoming = (source, previous) if target != source else self.arrival
        if source >= 0:
            self._learn(source, self.arrival, previous, image, audio)
            source = self.variants.get((source, self.arrival), source)
            if target != self.node:
                incoming = (source, previous)
            target = self.variants.get((target, incoming), target)
            if target != source:
                self.edges[source][target, previous] += 1
                self.departures[source, self.arrival][target, previous] += 1
                self.arrival = incoming
                self.last_change = self.tick
        self.node = target
        node = self.places[target]
        if source != target and node.visits and self.tick - node.last >= 12:
            # Repeat keyframes only correct drift after two matching images.
            prior = self.prior.get(target)
            if (prior is not None and self.previous_visual is not None and
                    int(np.ptp(image[0])) >= 20 and gap(node.image, image) <= 3 and
                    gap(prior, self.previous_visual) <= 5):
                self.pose.correct(node.x, node.y, node.heading)
                self.loop = True
                self.closures += 1
        self.previous_visual = image
        node.last = self.tick
        node.visits += 1
        if verified and index is not None:
            node.progress = max(node.progress, index)
        self.recent.append((target, index))
        if source != target or self.tick % 8 == 1:
            self.hop = None
        if self.tick % 8 == 1 or self.loop:
            self.plan()

    def cycling(self):
        if self.tick < self.cooldown or len(self.recent) < 12:
            return False
        for seq in zip(*self.recent):
            # Test both physical and reference identities, independently.
            for width in range(3, min(48, len(seq)//2)+1):
                if (seq[-width:] == seq[-2*width:-width] and
                        None not in seq[-width:] and len(set(seq[-width:])) >= 3):
                    return True
        if len(self.recent) == self.recent.maxlen:
            steps = [k for _, k in self.recent if k is not None]
            if len(steps) >= 72 and max(steps)-min(steps) < 32:
                return True
            if len({n for n, _ in self.recent}) <= 5:
                return True
        return False

    def plan(self, avoid=()):
        """Choose a reachable waypoint and the observed first action to get there."""
        self.searches += 1
        self.goal, self.hop = -1, None
        seen, todo = {self.node}, deque([(self.node, None, 0)])
        best = None
        while todo and len(seen) < 256:
            here, first, depth = todo.popleft()
            if depth >= 24:
                continue
            for (nxt, move), support in self.edges[here].most_common():
                if nxt in seen or (first is None and nxt in avoid):
                    continue
                seen.add(nxt)
                step = move if first is None else first
                todo.append((nxt, step, depth+1))
                spot = self.places[nxt]
                # Favor progress validated over several observations, then
                # shorter, better-supported, less frequently visited paths.
                score = (spot.progress - 2*depth - min(32, spot.visits),
                         support, -nxt)
                if best is None or score > best:
                    best, self.goal, self.hop = score, nxt, step
        return self.hop

    def escape(self):
        avoid = {n for n, _ in list(self.recent)[-16:]}
        self.cooldown = self.tick + 24
        self.recent.clear()
        return self.plan(avoid)

    def event(self, policy, escape=False):
        p = self.pose
        return dict(step=self.tick, x=p.x, y=p.y, heading=p.heading, node=self.node,
                    loop=self.loop, escape=escape, goal=self.goal, policy=policy,
                    known=len(self.places), splits=self.splits, searches=self.searches)
