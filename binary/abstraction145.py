"""Cost of simplifying the sensor history versus simplifying the prediction.

For each resolution, keep the *same* three counterfactual motor trials per
cart history. A pooled goal label supports fewer queries than a trajectory.
This diagnostic never selects a resolution on held-out scores.
"""

from . import transfer145 as cart
from .consequence145 import Consequences


def compress(history, width):
    return tuple((x//width)*width for x in history)


def compare():
    train, test = cart._split()
    train_views = [c+s for c, s in cart._sense(train, cart.TRAIN_SEED)]
    inputs = [c+s for c, s in cart._sense(test, cart.TEST_SEED)]
    labels = cart._labels(train, cart.MOTOR)
    reports, decisions = {}, {}
    for width in (1, 4, 8, 16):
        xs = [compress(x, width) for x in train_views]
        queries = [compress(x, width) for x in inputs]
        for goal_only in (False, True):
            learner = Consequences.fit(
                (x, a, (255*cart._success(y),) if goal_only else y)
                for x, futures in zip(xs, labels, strict=True)
                for a, y in enumerate(futures))
            key = ("goal" if goal_only else "trajectory")+"_"+str(width)
            estimates = [tuple(learner.predict(q, a) for a in cart.ACTIONS) for q in queries]
            if goal_only:
                decisions[key] = [max(cart.ACTIONS, key=lambda a: row[a][0]) for row in estimates]
            else:
                decisions[key] = list(map(cart._choose, estimates))
            reports[key] = learner.stats()
    for split, motor in (("normal", cart.MOTOR), ("weaker", cart.WEAKER)):
        targets = cart._labels(test, motor)
        for key, actions in decisions.items():
            reports[key][split] = sum(cart._success(truth[a]) for truth, a
                                      in zip(targets, actions, strict=True))
    return reports
