"""Two time scales for 142. React each decision, plan over a graph every eight."""

from collections import deque

from .experience import AdaptiveNavigator
from .navigation import Navigator
from .spatial import MentalMap, gap


class MappedNavigator(AdaptiveNavigator):
    def __init__(self, route, lessons, atlas):
        super().__init__(route, lessons)
        self.atlas = atlas
        self.spatial = MentalMap()
        self.arrivals = deque(maxlen=4)
        self.approach = deque(maxlen=5)
        self.active = -1
        self.consistent = self.holdoff = self.suspend = 0
        self.exact = True
        self.escape = False
        self.switched = None

    def observe(self, rgb, previous):
        self.previous = previous
        self.switched = None
        self.escape = False
        super().observe(rgb, previous)

    def successor(self, src, error):
        expected = src + 1
        # Preserve the local sequence across a transient flash or a sprite
        # passing through the frame. Never extend a weak match indefinitely.
        if (self.consistent >= 4 and error[expected] <= 17 and
                not any(e > 12 for e in self.approach)):
            return expected
        return Navigator.successor(self, src, error)

    def _adopt(self, match, reason):
        cost, path, i = match
        self.active = path
        self.route = self.atlas.paths[path].route
        self.position = i
        self.history.clear()
        self.blocked.clear()
        self.failures.clear()
        self.approach.clear()
        self.consistent = 0
        self.switched = reason
        self.holdoff = self.clock + 16
        self.trace.update(match=i, context_cost=cost,
                          visual_error=gap(self.last_image, self.route.views[i]))

    def sense(self, rgb, row):
        super().sense(rgb, row)
        audio = row[40:45]
        self.arrivals.append((self.last_image, audio, self.previous))
        if self.trace["prediction"] == "hit":
            self.consistent += 1
        else:
            self.consistent = 0
        self.exact = self.exact and not self.difference and self.active == -1
        chart = self.spatial
        chart.update(rgb, self.last_image, audio, self.previous, self.position,
                     self.consistent >= 3 and self.trace["visual_error"] <= 6)
        if not self.queue and self.clock >= self.holdoff:
            offer = self.atlas.offers().get(self.position)
            if offer and not self.exact and self.active == -1 and self.consistent >= 2:
                score, wins, support, ids = offer
                match = self.atlas.match(self.arrivals, chart.pose,
                                         [(p, self.position) for p in ids])
                if match:
                    self._adopt(match, "paired")
                    self.trace.update(gain=score, winning_seeds=wins, support=support)
            elif (self.position is None and self.clock % 8 == 0
                  and self.clock >= self.suspend and not self.counterturn):
                match = self.atlas.match(self.arrivals, chart.pose)
                if match:
                    self._adopt(match, "rejoin")
        if self.position is None or not self.consistent:
            self.approach.clear()
        if self.position is not None:
            self.approach.append(self.trace["visual_error"])

    def _prepare_escape(self, rng):
        chart = self.spatial
        if self.exact or self.queue or not chart.cycling():
            return
        self.escape = True
        alternative = chart.escape()
        self.reason = "repeated circuit"
        if alternative:
            self.queue.extend([alternative, alternative, ("MOVE_FORWARD",)])
        else:
            side = rng.choice(("LEFT", "RIGHT"))
            self.queue.extend([(), ("USE",), ("MOVE_BACKWARD",),
                               ("MOVE_" + side,), ("MOVE_" + side,),
                               ("TURN_" + side,), ("MOVE_FORWARD",), ("MOVE_FORWARD",)])
        self.suspend = self.clock + len(self.queue) + 5
        self.holdoff = self.suspend

    def choose(self, fallback, repeated, rng):
        chart = self.spatial
        self._prepare_escape(rng)
        if self.clock < self.suspend:
            self.position = None
        # A visually plausible exit far from its demonstrated approach
        # must be checked again before it can count as a route prediction.
        rejected = False
        if self.position == len(self.route.moves)-1:
            if (self.trace["visual_error"] > 6 or len(self.approach) < min(3, len(self.route.moves))
                    or max(self.approach) > 9):
                self.position = None
                rejected = True
        if self.position is None and not self.queue and chart.hop is None and self.clock % 4 == 0:
            chart.plan()
        move, trace = Navigator.choose(self, fallback, repeated, rng)
        if trace["policy"] == "forecast":
            if chart.hop is not None and chart.goal != -1 and chart.places[chart.goal].progress >= 0:
                move = chart.hop
                trace.update(policy="waypoint")
            else:
                recalled = self.lessons.recall(self.sample)
                if recalled is not None:
                    move = recalled
                    trace.update(policy="experience")
            safer = self.lessons.safer(self.key, move) if "USE" not in move else None
            if safer is not None:
                move, prior, risk = safer
                trace.update(policy="survival", prior_risk=prior, risk=risk)
        elif trace["policy"] == "route" and self.active != -1:
            trace.update(policy="winning_path")
        trace.update(spatial=chart.event(trace["policy"], self.escape), path=self.active,
                     switch=self.switched, exit_rejected=rejected)
        return move, trace
