"""126. All methods see the same questions. Compare at the whole-world level."""
import numpy as np

import network126 as net
import world126 as world


BATCH = 64
STEPS = 8192
VALIDATE = 1024
VAL_BATCHES = 4
TEST_BATCHES = 64
FINAL = ('familiar', 'regional')
TARGET = 'large.active'
CONTROLS = ('large.none', 'large.random', 'large.coverage', 'small.active', 'transformer.active')


def assess(predict, split, index, batch=BATCH):
    e = world.episode(split, index, batch)
    prior = predict(e.context)
    choices = world.choose(e.context, e.panels, prior)
    choices['random'] = world.random_choice(split, index, batch)
    # One common prediction before any follow-up. No mining across probes.
    frozen = {'none': prior}
    for name, selected in choices.items():
        frozen[name] = predict(world.reveal(e, selected))
    return {k: {**world.score(e, frozen[k]), **world.planning(e, frozen[k])} for k in world.POLICIES}


def paired(difference):
    n = len(difference)
    mean = float(np.mean(difference))
    se = float(np.std(difference, ddof=1)/np.sqrt(n))
    return dict(worlds=n, gain=mean, se=se, supported=mean > 2*se, adverse=mean < -2*se)


def reduce(rows):
    """Collect one observation per metric, arm and world without pooling cells."""
    scores = {}
    for batch in rows:
        for arm, metrics in batch.items():
            for key, data in metrics.items():
                scores.setdefault(arm, {}).setdefault(key, []).append(data)
    return {k: {m: np.concatenate(values) for m, values in v.items()} for k, v in scores.items()}


def means(arms):
    return {k: {m: float(v.mean()) for m, v in row.items()} for k, row in arms.items()}


def summarize(rows):
    scores = reduce(rows)
    expected = {n+'.'+p for n in net.NAMES for p in world.POLICIES}
    if set(scores) != expected:
        raise ValueError('Missing evaluation arm')
    count = len(scores[TARGET]['motion'])
    for metrics in scores.values():
        if set(metrics) != {'motion', 'links', 'brier', 'both', 'endpoint', 'path', 'goals', 'forecast'}:
            raise ValueError('Missing metric')
        for values in metrics.values():
            if values.shape != (count,) or not ((values >= 0) & (values <= 1)).all():
                raise ValueError('Invalid score vector')
    contrasts = {k: {m: paired((values-scores[k][m])*(-1 if m == 'brier' else 1))
                     for m, values in scores[TARGET].items()} for k in CONTROLS}
    return dict(worlds=count, means=means(scores), paired=contrasts)


def decision(test):
    if set(test) != set(FINAL) or any(s['worlds'] != BATCH*TEST_BATCHES for s in test.values()):
        raise ValueError('Inadequate held-out worlds')
    checks = {}
    for split in FINAL:
        paired_scores = test[split]['paired']
        # Primary question is useful intervention on new worlds. Report size
        # and head-to-head comparisons even if the main test misses.
        checks[split] = {k: v['motion']['supported'] for k, v in paired_scores.items()}
    return dict(motion=checks,
                useful=all(row['large.random'] and row['large.none'] for row in checks.values()),
                beats_coverage=all(row['large.coverage'] for row in checks.values()),
                size_helps=all(row['small.active'] for row in checks.values()),
                beats_transformer=all(row['transformer.active'] for row in checks.values()),
                passed=all(all(row.values()) for row in checks.values()))
