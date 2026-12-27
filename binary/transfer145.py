"""Does the same integer predictor make useful decisions away from Hangar?

This small cart simulator supplies camera centroids and impact sound levels,
not RGB frames or real recordings. All three motor commands start at exactly
the same history. A frozen model trained with one motor is also evaluated
with a weaker one. No game data, test targets or simulator state reach the fit.
"""

from itertools import product
import json
from random import Random

from binary.consequence145 import Consequences


TARGET = 128
MOTOR = 6
WEAKER = 4
TRAIN = 1024
TEST = 384
SPLIT_SEED, TRAIN_SEED, TEST_SEED, SHUFFLE_SEED = range(14571001, 14571005)
# Keep the unpowered command first to break prediction ties conservatively.
PULSES = (0, -1, 1)
ACTIONS = tuple(range(len(PULSES)))


def _observe(initial, rng):
    """Three camera positions before a strike, then two microphone levels."""
    x, v, kick = initial
    centers = tuple(TARGET+x-dt*v+rng.randint(-1, 1) for dt in (4, 2, 0))
    # Impact from the left pushes right. The second microphone also hears it.
    loud, soft = 10+5*abs(kick), 10+abs(kick)
    peaks = (loud, soft) if kick > 0 else (soft, loud)
    sound = tuple(level+rng.randint(-2, 2) for level in peaks)
    return centers, sound


def _future(initial, action, motor):
    """External integer simulator. Impulse, one motor pulse, then coast."""
    x, v, kick = initial
    speed = v+kick+motor*PULSES[action]
    # |x| <= 16 and |speed| <= 16. Even the last reading lies in [48, 208].
    return tuple(TARGET+x+dt*speed for dt in (1, 2, 3, 4))


def _split():
    # Disjoint triples of offset, speed and impact. Reuse exactly the same
    # test starts for the changed motor to isolate that intervention.
    states = list(product(range(-16, 17), range(-3, 4), (*range(-7, -1), *range(2, 8))))
    Random(SPLIT_SEED).shuffle(states)
    return states[:TRAIN], states[TRAIN:TRAIN+TEST]


def _sense(starts, seed):
    rng = Random(seed)
    return [_observe(state, rng) for state in starts]


def _contexts(samples):
    # Pair every camera history with a different trial's entire stereo packet.
    # A cyclic permutation of a shuffled order preserves the exact marginal.
    order = list(range(len(samples)))
    Random(SHUFFLE_SEED).shuffle(order)
    other = dict(zip(order, order[1:]+order[:1], strict=True))
    for i, (camera, sound) in enumerate(samples):
        yield dict(camera=camera, stereo=sound, both=camera+sound,
                   shuffled=camera+samples[other[i]][1])


def _cost(positions):
    x, speed = abs(positions[-1]-TARGET), abs(positions[-1]-positions[-2])
    return x+2*speed


def _success(positions):
    return (abs(positions[-1]-TARGET) <= 10 and
            abs(positions[-1]-positions[-2]) <= 4)


def _choose(predicted):
    """Use only forecasts and the requested target, never hidden speed."""
    return min(ACTIONS, key=lambda a: (not _success(predicted[a]), _cost(predicted[a])))


def _labels(starts, motor):
    return [tuple(_future(state, a, motor) for a in ACTIONS) for state in starts]


def _fit(starts, samples):
    rows = list(_contexts(samples))
    labels = _labels(starts, MOTOR)
    models = {}
    for mode in ("both", "camera", "stereo"):
        models[mode] = Consequences.fit(
            [(row[mode], a, outcomes[a])
             for row, outcomes in zip(rows, labels, strict=True) for a in ACTIONS])
    wins = [sum(_success(futures[a]) for futures in labels) for a in ACTIONS]
    fixed = max(ACTIONS, key=lambda a: wins[a])
    return models, fixed


def _predict(models, samples):
    """Generate the full decision record before computing any test target."""
    marginal = tuple(models["both"].marginal(a) for a in ACTIONS)
    plans = []
    for views in _contexts(samples):
        forecasts = {"no_history": marginal}
        for mode, row in views.items():
            model = models["both" if mode == "shuffled" else mode]
            forecasts[mode] = tuple(model.predict(row, a) for a in ACTIONS)
        plans.append({k: (_choose(v), v) for k, v in forecasts.items()})
    return plans


def _score(plans, targets, fixed):
    # Sum absolute errors over every action and camera time, including
    # unchosen commands. Denominator and numerator remain exact integers.
    modes = {}
    fixed_success = [int(_success(y[fixed])) for y in targets]
    for mode in plans[0]:
        total = wins = gained = lost = 0
        for plan, truth, default in zip(plans, targets, fixed_success, strict=True):
            action, forecast = plan[mode]
            total += sum(abs(pred-value) for a in ACTIONS
                         for pred, value in zip(forecast[a], truth[a], strict=True))
            win = int(_success(truth[action]))
            wins += win
            gained += int(win > default)
            lost += int(win < default)
        modes[mode] = dict(wins=wins, absolute_error=total, gained_vs_fixed=gained,
                           lost_vs_fixed=lost)
    fixed_counts = [sum(_success(y[a]) for y in targets) for a in ACTIONS]
    return dict(starts=len(plans), forecast_values=len(plans)*len(ACTIONS)*4,
                fixed_wins=fixed_counts[fixed], all_fixed=fixed_counts,
                reachable=sum(any(_success(z) for z in y) for y in targets), modes=modes)


def run():
    train, test = _split()
    models, fixed = _fit(train, _sense(train, TRAIN_SEED))
    samples = _sense(test, TEST_SEED)
    before = json.dumps({k: v.to_dict() for k, v in models.items()}, sort_keys=True)
    predictions = _predict(models, samples)
    normal = _score(predictions, _labels(test, MOTOR), fixed)
    shifted = _score(predictions, _labels(test, WEAKER), fixed)
    # The new setting is hidden and the pre-action sensors are unchanged.
    # Verify a return to the old condition after reload without fitting again.
    if json.dumps({k: v.to_dict() for k, v in models.items()}, sort_keys=True) != before:
        raise RuntimeError("The frozen predictor changed")
    reloaded = {k: Consequences.from_dict(v) for k, v in json.loads(before).items()}
    if _predict(reloaded, samples) != predictions:
        raise RuntimeError("Forecasts or choices changed after reload")
    return dict(train_starts=len(train), actions=len(ACTIONS), fixed_action=fixed,
                split_seed=SPLIT_SEED, train_seed=TRAIN_SEED, test_seed=TEST_SEED,
                shuffle_seed=SHUFFLE_SEED, motor=MOTOR, weaker_motor=WEAKER,
                normal=normal, weaker=shifted, reload_identical=True,
                full_memory=models["both"].stats())


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
