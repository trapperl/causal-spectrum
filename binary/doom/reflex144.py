"""A champion route with sensory corrections from matched practice outcomes."""

import numpy as np

from .arena144 import STRIDE, CHAMPION, LIMIT
from .landmarks144 import RouteMap, context


def pad(plan):
    if not 0 < len(plan) <= LIMIT:
        raise ValueError("Invalid Hangar plan length")
    return tuple(map(tuple, plan)) + ((),)*(LIMIT-len(plan))


def assess(chart, trail):
    # No winning route supplies an observation after its exit. The final
    # recovery therefore uses the last regular place and the live end view.
    state = chart.assess(trail[:CHAMPION//STRIDE])
    if len(trail) > CHAMPION//STRIDE:
        state["risk"] = 100
    return state


def features(chart, trail):
    state = assess(chart, trail)
    return (context(trail), state["risk"], state["lag"], state["error"],
            int(state["uncertain"]))


def outcome(r):
    # First protect the original horizon. Also retain late recoveries.
    return 2*int(r.by544) + int(r.status == "exit")


def paired(base, alternative, at):
    i = at//STRIDE
    if base.seed != alternative.seed:
        raise ValueError("Training pair has different seeds")
    if len(base.prefixes) <= i:
        if base.digest != alternative.digest:
            raise RuntimeError("Result changed before the proposed correction")
        return False
    if base.prefixes[i:i+1] != alternative.prefixes[i:i+1]:
        raise RuntimeError("Sensory history differs before the correction")
    return True


class Change:
    """Estimate local action value from paired gains and harms, including ties."""

    def __init__(self, at, plan, cases):
        self.at, self.plan = at, tuple(map(tuple, plan))
        self.cases = cases
        if at % STRIDE or not 0 <= at <= CHAMPION or len(plan) != LIMIT:
            raise ValueError("Bad correction dimensions")
        if not cases:
            raise ValueError("Empty correction memory")
        self.views = np.asarray([v for v, *_ in cases], dtype=np.int16).reshape(-1, 3, 40)
        self.details = np.asarray([row[1:] for row in cases], dtype=np.int32)

    def to_dict(self):
        return dict(at=self.at, plan=self.plan, cases=self.cases)

    @classmethod
    def fit(cls, chart, at, plan, matches):
        cases, seen = [], set()
        for base, alt in matches:
            if base.seed in seen:
                raise ValueError("A seed voted twice")
            seen.add(base.seed)
            if paired(base, alt, at):
                before = base.trail[:at//STRIDE+1]
                cases.append((*features(chart, before), outcome(alt)-outcome(base)))
        return cls(at, plan, cases) if cases else None

    def vote(self, query):
        view, risk, lag, error, uncertain = query
        diff = np.abs(self.views - np.asarray(view, dtype=np.int16).reshape(3, 40))
        d = diff.sum(axis=2, dtype=np.int32)
        visual = (4*d[:, 0] + 2*d[:, 1] + d[:, 2] + 140)//280
        risk0, lag0, err0, unsure0, delta = self.details.T
        # Retain the timing of a mismatch and whether a location was ambiguous.
        cost = (2*visual + np.abs(risk0-risk)//3 + np.minimum(18, 3*np.abs(lag0-lag))
                + np.minimum(18, np.abs(err0-error)) + 5*np.abs(unsure0-uncertain))
        k = min(15, len(cost))
        cutoff = min(66, int(np.partition(cost, k-1)[k-1]))
        near = delta[cost <= cutoff]
        return dict(risk=risk, lag=lag, error=error, uncertain=bool(uncertain),
                    support=len(near), gains=int((near > 0).sum()), losses=int((near < 0).sum()),
                    net=int(near.sum()))


def allowed(vote, threshold, support):
    return (vote["risk"] >= threshold and vote["gains"] >= support and
            vote["gains"] > vote["losses"] and vote["net"] > 0)


class Reflex:
    """One observable choice per game. The seed is never a policy input."""

    def __init__(self, champion, chart, changes, threshold=65, support=2):
        self.champion = tuple(map(tuple, champion))
        self.chart = chart
        self.changes = {c.at: c for c in changes}
        if len(self.champion) != CHAMPION or len(self.changes) != len(changes):
            raise ValueError("Invalid champion or duplicate correction")
        for at, c in self.changes.items():
            if c.plan[:at] != self.champion[:at]:
                raise ValueError("Correction changed a prior move")
        self.threshold, self.support = threshold, support

    def inspect(self, trail, at):
        if at not in self.changes:
            return None
        if len(trail)*STRIDE != at + STRIDE:
            raise ValueError("Expected only observations through the fork")
        return self.changes[at].vote(features(self.chart, trail))

    def choose(self, trail, at):
        vote = self.inspect(trail, at)
        if vote is not None and allowed(vote, self.threshold, self.support):
            return at, self.changes[at].plan
        return None

    def to_dict(self):
        return dict(format="hangar-reflex-144", champion=self.champion,
                    chart=self.chart.to_dict(), threshold=self.threshold, support=self.support,
                    changes=[c.to_dict() for c in self.changes.values()])

    @classmethod
    def from_dict(cls, data):
        if data["format"] != "hangar-reflex-144":
            raise ValueError("Expected a 144 checkpoint")
        return cls(data["champion"], RouteMap.from_dict(data["chart"]),
                   [Change(**c) for c in data["changes"]], data["threshold"], data["support"])
