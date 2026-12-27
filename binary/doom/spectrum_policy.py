"""A finite action quotient for one sensor-conditioned turn on a supplied route."""

from collections import Counter
from itertools import combinations

from binary.effect_rows import EffectTable

from .arena145 import OFFSETS

FORK = 448
INDEX = OFFSETS.index(FORK)
ACTIONS = (0, 1, 2)
MODES = {"grouped": (0, 1, 2, 3, 4, 5), "raw": (0, 1, 2, 3, 4, 5),
         "vision": (0, 2, 4), "instant": (0, 1), "blind": ()}


def cues(trail):
    """Only three pre-action sensor samples. No seed, buttons, reward or game state."""
    if len(trail) != INDEX+1:
        raise ValueError("Expected the exact pre-intervention sensor prefix")
    old, prev, now = trail[-3:]
    for x in (old, prev, now):
        if len(x) != 40 or any(type(k) is not int or not 0 <= k <= 255 for k in x):
            raise ValueError("Expected integer landmark samples")
    lateral = sum(v if i % 8 >= 4 else -v for i, v in enumerate(now[:32]))
    return (lateral, now[37], sum(now[:32])-sum(prev[:32]), now[37]-prev[37],
            sum(now[:32])-sum(old[:32]), now[35]+now[36]-old[35]-old[36])


def thresholds(rows):
    if not rows:
        raise ValueError("No training start reached the decision")
    return tuple(sorted(x[i] for x, _ in rows)[(len(rows)-1)//2] for i in range(6))


def history(x, limits, mode):
    return tuple(int(x[i] > limits[i]) for i in MODES[mode])


def table(rows):
    t = EffectTable(ACTIONS)
    for h, outcomes in rows:
        for action, won in zip(ACTIONS, outcomes, strict=True):
            if type(won) is not int or won not in (0, 1):
                raise ValueError("Expected three paired binary outcomes")
            t.add(h, action, won)
    return t.freeze()


def _best(t, h):
    best, wins, size = 0, 0, 1
    for a in ACTIONS:
        row = t.row(h, a)
        n = sum(w for _, w in row)
        k = sum(y*w for y, w in row)
        if k*size > wins*n:
            best, wins, size = a, k, n
    return best


def _witnesses(early, full, members):
    """Report which equalities failed and which pasts distinguish identical present cues."""
    result = {"split": [], "past": []}
    for h, g in combinations(members, 2):
        action = full.probe(h, g)
        if action is None:
            continue
        evidence = (h, g, action, full.row(h, action), full.row(g, action))
        if early.label(h) is not None and early.label(h) == early.label(g):
            result["split"].append(evidence)
        if h[:2] == g[:2]:
            result["past"].append(evidence)
    return result


class Policy:
    def __init__(self, mode, limits, patches, choices):
        self.mode, self.limits = mode, limits
        self.patches, self.choices = patches, choices

    def explain(self, x):
        h = history(x, self.limits, self.mode)
        return self.choices.get(h, (0, "unseen"))

    def choose(self, trail, at, choices):
        if at != FORK:
            return None
        if choices:
            raise ValueError("Unexpected earlier correction")
        action, _ = self.explain(cues(trail))
        return (action, self.patches[action]) if action else None


def fit(first, second, calibration, patches, mode="grouped"):
    """Freeze classes before calibration. Pool validation only within certified rows."""
    limits = thresholds(first)

    def encode(rows):
        return [(history(x, limits, mode), ys) for x, ys in rows]

    early_rows = encode(first)
    training = early_rows + encode(second)
    early, full = table(early_rows), table(training)
    members = sorted({h for h, _ in training})
    valid = {h for h in members if full.label(h) is not None and full.support(h, 0) >= 2}
    winners = {h: _best(full, h) for h in valid}

    def bucket(h):
        return h if mode == "raw" else full.label(h)

    own, pooled, checks = Counter(), Counter(), Counter()
    for h, ys in encode(calibration):
        if h not in valid:
            continue
        if len(ys) != len(ACTIONS) or any(type(y) is not int or y not in (0, 1) for y in ys):
            raise ValueError("Expected three paired binary calibration outcomes")
        for candidate in ACTIONS:
            gain = ys[candidate] - ys[0]
            own[h, candidate] += gain
            pooled[bucket(h), candidate] += gain
        checks[bucket(h)] += 1
    choices, records = {}, []
    for h in members:
        b = bucket(h)
        a = winners.get(h, 0)
        if h not in valid:
            why = "too_sparse"
        elif not a:
            why = "keep_best_or_tied"
        elif own[h, a] < 0:
            why = "local_loss"
        elif checks[b] < 2 or pooled[b, a] <= 0:
            why = "unconfirmed"
        else:
            why = "correct"
        choices[h] = (a if why == "correct" else 0, why)
        records.append(dict(key=h, label=full.label(h), n=full.support(h, 0),
                            rows=[full.row(h, k) for k in ACTIONS], eligible=h in valid,
                            winner=winners.get(h), local_net=own[h, a], check_count=checks[b],
                            check_net=pooled[b, a], decision=choices[h],
                            action_checks=[dict(local_net=own[h, k], check_net=pooled[b, k])
                                           for k in ACTIONS]))
    audit = dict(early=early.audit(), full=full.audit(), eligible=len(valid),
                 eligible_merges=len(valid)-len({bucket(h) for h in valid}),
                 thresholds=limits, members=records)
    if mode == "grouped":
        audit.update(_witnesses(early, full, sorted(valid)))
    return Policy(mode, limits, patches, choices), audit
