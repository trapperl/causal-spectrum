"""Predict an outcome for each control option, intervene and observe again."""

from binary.consequence145 import Consequences
from .arena145 import CHAMPION, LIMIT, OFFSETS
from .landmarks144 import context
from .places145 import Places
from .forecast145 import conditional


def target(result, index):
    """Observation one checkpoint ahead, its availability and two exit labels."""
    live = index+1 < len(result.trail)
    view = result.trail[index+1] if live else (0,)*40
    return tuple(view) + (255*live, 255*result.by538, 255*(result.status == "exit"))


def pair(before, after, at):
    i = OFFSETS.index(at)
    if (before.seed != after.seed or len(before.prefixes) <= i
            or before.prefixes[i:i+1] != after.prefixes[i:i+1]):
        raise RuntimeError("Alternative did not share its pre-action history")
    history = context(before.trail[:i+1])
    return [(history, a, target(row, i)) for a, row in enumerate((before, after))]


def plan_with(plan, at, patch):
    if at not in OFFSETS or not patch or at+len(patch) > LIMIT or len(plan) != LIMIT:
        raise ValueError("Invalid correction interval")
    return plan[:at]+patch+plan[at+len(patch):]


def fit_banks(tables):
    return {at: Consequences.fit(rows) for at, rows in tables.items() if rows}


class Planner:
    """Frozen policy. The graph never receives the control cursor or seed."""

    def __init__(self, plan, places, patches, first, second=None, *, use_map=True):
        self.plan, self.places = tuple(map(tuple, plan)), places
        self.patches = {int(k): tuple(map(tuple, v)) for k, v in patches.items()}
        self.first = first
        self.second = {} if second is None else second
        self.use_map = use_map
        if len(self.plan) != LIMIT or any(self.plan[CHAMPION:]):
            raise ValueError("Expected a padded 538-decision route")
        for at in first.keys() | self.second.keys():
            plan_with(self.plan, at, self.patches[at])

    def explain(self, trail, at, choices):
        if len(choices) >= 2:
            return None
        if choices and choices[-1][0]+len(self.patches[choices[-1][0]]) > at:
            return None
        bank = (self.second if choices else self.first).get(at)
        if bank is None:
            return None
        if len(trail) != OFFSETS.index(at)+1:
            raise ValueError("Policy requires just the current prefix")
        history = context(trail)
        keep, change = [bank.predict(history, a) for a in (0, 1)]
        error, support = bank.support(history, 1)
        risk = 255-keep[41] if at < CHAMPION else 255
        advantage = 2*(change[41]-keep[41]) + change[42]-keep[42]
        bonus = 0
        # Location is a bounded extra vote. An early terminal prediction
        # cannot be interpreted as a new view. Keep exit utility primary.
        if self.use_map and min(keep[40], change[40]) >= 192:
            now = self.places.locate(trail)
            a, b = [self.places.locate([*trail[-2:], conditional(y)]) for y in (keep, change)]
            if max(now["error"], a["error"], b["error"]) <= 24 and min(a["margin"], b["margin"]):
                bonus = 6*max(-3, min(3, a["distance"]-b["distance"]))
        # Even a good-looking forecast needs paired outcome support.
        admissible = risk >= 64 and error <= 28 and support >= 2 and advantage > 0
        use = admissible and advantage+bonus >= 24
        return dict(risk=risk, nearest=error, support=support, advantage=advantage,
                    map_vote=bonus, take=use, would_without_map=admissible and advantage >= 24,
                    keep=keep[41:], change=change[41:])

    def choose(self, trail, at, choices):
        decision = self.explain(trail, at, choices)
        if decision and decision["take"]:
            return at+1, self.patches[at]
        return None

    def to_dict(self):
        def encode(bank):
            return {str(k): v.to_dict() for k, v in bank.items()}
        return dict(format="hangar-145", plan=self.plan, places=self.places.to_dict(),
                    patches={str(k): v for k, v in self.patches.items()},
                    first=encode(self.first), second=encode(self.second), use_map=self.use_map)

    @classmethod
    def from_dict(cls, data):
        if data["format"] != "hangar-145":
            raise ValueError("Expected experiment 145")
        def decode(bank):
            return {int(k): Consequences.from_dict(v) for k, v in bank.items()}
        return cls(data["plan"], Places.from_dict(data["places"]), data["patches"],
                   decode(data["first"]), decode(data["second"]), use_map=data["use_map"])
