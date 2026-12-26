"""A demonstrated default, multiple location hypotheses and map-led recovery."""

from collections import Counter, deque

import numpy as np

from .belief import Belief
from .experience import context, danger
from .guide143 import WINDOW
from .navigation import descriptor
from .odometry import Odometry, _sin
from .regions import Regions


def bearing(x, y):
    """Nearest of 32 headings by projection, clockwise from east."""
    return max(range(0, 256, 8), key=lambda h: x*_sin(2*h+128) + y*_sin(2*h))


def turn(now, goal):
    delta = (goal-now+128) % 256 - 128
    return ("TURN_RIGHT",) if delta > 0 else ("TURN_LEFT",)


class Chart:
    """Live regions. Only regions already visited can be named as graph goals."""

    def __init__(self):
        self.graph = Regions()
        self.pose = Odometry()
        self.tick = self.plans = 0
        self.goal = -1
        self.revisit = False

    def update(self, rgb, image, audio, previous):
        self.tick += 1
        self.pose.update(rgb, previous)
        before = self.graph.revisits
        self.graph.update(self.pose, image, audio, previous)
        self.revisit = before != self.graph.revisits

    def event(self, policy, escape=False):
        return dict(step=self.tick, x=self.pose.x, y=self.pose.y, heading=self.pose.heading,
                    node=self.graph.current, known=len(self.graph), goal=self.goal,
                    loop=self.revisit, escape=escape, policy=policy, searches=self.plans,
                    kind=self.graph.kind(self.graph.current))


class Wayfinder:
    """The cursor is a control prior, distinct from the sensory location filter."""

    def __init__(self, route, lessons, guide):
        if len(route.moves) != len(guide.poses):
            raise ValueError("Route and reference map disagree")
        self.route, self.lessons, self.guide = route, lessons, guide
        self.belief = Belief(route, guide.sounds)
        self.spatial = Chart()
        self.cursor = 0
        self.exact = True
        self.errors = deque(maxlen=WINDOW)
        self.bad = self.lost = self.alignments = 0
        self.changed = self.considered = False
        self.eligible = True
        self.pending = None
        self.rejoins = Counter()
        self.last_anchor = None
        self.reliable = {}
        self.escape = deque()
        self.recent = deque(maxlen=36)
        self.last_red = None

    def observe(self, rgb, previous):
        if self.spatial.tick and self.pending != previous:
            self.eligible = False
            self.changed = False
        self.pending = None
        self.previous = previous
        self.last_image = descriptor(rgb)

    def sense(self, rgb, row):
        chart = self.spatial
        cue = row[40:45]
        chart.update(rgb, self.last_image, cue, self.previous)
        self.belief.update(self.last_image, cue, self.previous)
        self.sample = context(self.last_image, row)
        r, g, b = rgb[:160:8, ::8].astype(np.int32).transpose(2, 0, 1)
        red = int((2*r-g-b).sum()) // (2*r.size)
        self.key = danger(row, self.last_red is not None and red >= self.last_red+12)
        self.last_red = red
        self.position = self.belief.best if self.belief.confident else None
        self.gate_result = None
        self.mode = None
        self.reference_error = None
        i = self.cursor
        if i < len(self.route.moves):
            delta = np.abs(self.route.views[i]-self.last_image)
            self.exact &= not bool(np.any(delta))
            clipped = np.minimum(delta, 48)
            self.reference_error = int(2*clipped[0].sum()+clipped[1].sum()) // (3*128)
            if not self.lost:
                self.errors.append(self.reference_error)
                aligned = self.position is not None and abs(self.position-i) <= 3
                # A transient unfamiliar view is insufficient to abandon the tape.
                bad = (len(self.errors) == WINDOW and
                       sum(self.errors) > self.guide.limits[i]*WINDOW and not aligned)
                self.bad = self.bad+1 if bad else 0
                if i == 0 and self.last_anchor is None:
                    self._anchor(i)
                elif aligned and self.reference_error <= 9:
                    self._anchor(i)

    def _anchor(self, index):
        p, graph = self.spatial.pose, self.spatial.graph
        self.last_anchor = (index, p.x, p.y, p.heading)
        self.reliable[graph.current] = index

    def _target(self):
        # Transfer a short displacement from the demonstration into the live
        # frame at the last reliable alignment. Don't assume absolute coordinates.
        i, x, y, angle = self.last_anchor
        guide = self.guide
        end = min(i+10, len(guide.zones)-1)
        j = next((k for k in range(i+1, end+1)
                  if guide.zones[k] != guide.zones[i]), end)
        x0, y0, h0 = guide.poses[i]
        x1, y1, h1 = guide.poses[j]
        phase = 2*(angle-h0)
        c, s = _sin(phase+128), _sin(phase)
        x += ((x1-x0)*c - (y1-y0)*s) // 1024
        y += ((x1-x0)*s + (y1-y0)*c) // 1024
        return x, y, (angle+h1-h0) % 256, j

    def _recovery(self, fallback, rng):
        chart, guide = self.spatial, self.guide
        graph, pose = chart.graph, chart.pose
        self.recent.append(graph.current)
        if not self.escape and len(self.recent) == self.recent.maxlen and len(set(self.recent)) <= 3:
            side = rng.choice(("LEFT", "RIGHT"))
            self.escape.extend([(), ("USE",), ("MOVE_BACKWARD",), ("MOVE_"+side,),
                                ("MOVE_"+side,), ("TURN_"+side,), ("MOVE_FORWARD",)])
            self.recent.clear()
        if self.escape:
            chart.goal = -1
            self.mode = "escape"
            return self.escape.popleft(), "recovery"
        chart.plans += 1
        chart.goal = -1
        if self.last_anchor is not None:
            # First choice: verified region transitions to a recent route anchor.
            goals = {region for region, i in self.reliable.items()
                     if i >= self.last_anchor[0]-12}
            plan = graph.plan(graph.current, goals)
            if plan is not None:
                move, chart.goal = plan
                self.mode = "graph"
                return move, "waypoint"

            # A directed path may not exist. Steer toward a projected crossing
            # for a bounded interval, then allow ordinary local exploration.
            if self.lost <= 72 or self.lost % 64 < 24:
                tx, ty, heading, j = self._target()
                dx, dy = tx-pose.x, ty-pose.y
                close = abs(dx)+abs(dy) <= 24
                aim = heading if close else bearing(dx, dy)
                self.mode = "projection"
                if abs((aim-pose.heading+128) % 256-128) > 7:
                    return turn(pose.heading, aim), "waypoint"
                door = guide.kinds[guide.zones[j]] == "doorway" or "USE" in self.route.moves[j]
                if close and door and self.lost % 5 < 2:
                    return (() if self.lost % 5 == 0 else ("USE",)), "waypoint"
                return (("ATTACK", "MOVE_FORWARD") if self.key[0] else ("MOVE_FORWARD",)), "waypoint"
        safer = self.lessons.safer(self.key, fallback)
        return (safer[0], "survival") if safer else (fallback, "forecast")

    def _act(self, fallback, rng):
        i, n = self.cursor, len(self.route.moves)
        p = self.spatial.pose
        self.spatial.goal = -1
        # Correct a mismatched facing at the start using measured turn and
        # visual evidence. No access to the seed, forced prefix or test group.
        if (not self.lost and i == 0 and self.alignments < 3 and self.reference_error
                and abs((p.heading-self.guide.poses[0][2]+128) % 256-128) >= 4):
            self.alignments += 1
            self.spatial.plans += 1
            self.mode = "orient"
            return turn(p.heading, self.guide.poses[0][2]), "waypoint"

        if self.lost or i >= n or self.bad >= WINDOW:
            self.lost += 1
            self.changed = False
            pos = self.position
            # Do not restart from one attractive image or replay an infinite loop.
            if (not self.escape and self.lost >= 4 and pos is not None and
                    self.belief.error <= 7 and self.belief.streak >= 4 and
                    self.rejoins[pos//12] < 2 and pos >= self.last_anchor[0]-48):
                self.rejoins[pos//12] += 1
                self.cursor = i = pos
                self.lost = self.bad = 0
                self.recent.clear()
                self.errors.clear()
                self._anchor(pos)
                self.mode = "rejoin"
            else:
                return self._recovery(fallback, rng)

        if i == self.guide.fork and self.eligible and not self.considered and not self.rejoins:
            self.considered = True
            self.gate_result = self.guide.gate.decide(self.sample)
            self.changed = self.gate_result["allow"] and not self.exact
        self.cursor += 1
        if self.changed and self.guide.fork <= i < self.guide.fork+len(self.guide.plan):
            return self.guide.plan[i-self.guide.fork], "intervention"
        return self.route.moves[i], "rejoin" if self.mode == "rejoin" else "reference"

    def choose(self, fallback, repeated, rng):
        index = self.cursor
        default = self.route.moves[index] if index < len(self.route.moves) else fallback
        move, policy = self._act(fallback, rng)
        self.pending = move
        b = self.belief
        trace = dict(policy=policy, spatial=self.spatial.event(policy, self.mode == "escape"
                                                             and len(self.escape) == 6),
                     navigation=self.mode, cursor=index, match=b.best, error=b.error,
                     hypotheses=b.alternatives, confident=b.confident, margin=b.margin,
                     reference_error=self.reference_error, gate=self.gate_result,
                     changed_by_map=policy in ("waypoint", "rejoin") and move != default,
                     search_steps=self.lost)
        if policy in ("reference", "rejoin", "intervention"):
            trace.update(route_step=self.cursor-1, expected="exit" if self.cursor == len(
                         self.route.moves) else self.cursor)
        return move, trace
