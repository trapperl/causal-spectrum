"""Standalone Causal Spectrum pilot. Python 3.12, NumPy 2.3.5. Run python bitmotion.py."""
from collections import Counter
from itertools import product
import json
import numpy as np

# Only the simulator and sensor use floating point. These are the original
# paired motions and switch trials at Causal Spectrum commit 038f86b.
SEEDS = (11, 22, 33, 44, 55)
BASIC = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
ALL = tuple(product(range(4), range(2), range(2)))
WARM, STEPS, STREAMS = 6, 6, 64


def signal(rng, n):
    a = rng.normal(size=(n, 16))
    a -= a.mean(1, keepdims=True)
    a *= 2 / np.linalg.norm(a, axis=1, keepdims=True)
    x = np.zeros((n, 256), np.float32)
    start = rng.choice([0, 8, 128, 136], size=(n, 1))
    cells = np.array([r * 16 + c for r in range(2, 6) for c in range(2, 6)])
    x[np.arange(n)[:, None], start + cells] = a
    return x


def move(x, code):
    t, r, c = code
    tiles = np.rot90(x.reshape(-1, 2, 8, 2, 8), t, axes=(2, 4))
    return np.roll(tiles.reshape(-1, 16, 16), (8*r, 8*c), axis=(1, 2)).reshape(x.shape)


def sensor(x, bits):
    if bits == 1:
        return (x > .25)[..., None]
    if bits == 2:
        return np.stack([x > .25, x < -.25], axis=-1)
    raise ValueError(bits)


def examples(seed):
    rng = np.random.default_rng([94611, seed])
    acts = list(BASIC)*6
    rng.shuffle(acts)
    x, y = [], []
    for act in acts:
        z = signal(rng, 384)
        x.append(z)
        y.append(move(z, act))
        # Match the random draws for backgrounds in the original paired run.
        for _ in range(2):
            rng.integers(192, size=384)
            rng.uniform(-.25, .25, (384, 8, 8))
            rng.integers(3, size=(384, 4))
            rng.permutation(384)
    return np.stack(x), np.stack(y)


def streams(seed, sigma):
    rng = np.random.default_rng([94881, seed])
    a = rng.integers(0, len(ALL), size=STREAMS)
    b = (a + rng.integers(1, len(ALL), size=STREAMS)) % len(ALL)
    n = (WARM + STEPS)*STREAMS
    x = signal(rng, n)
    noise = rng.standard_normal((2, n, 256), dtype=np.float32) * sigma
    for kind in ('stable', 'one_exception', 'switch', 'unknown'):
        truth = np.tile(a, (WARM + STEPS, 1))
        if kind == 'one_exception':
            truth[WARM] = b
        if kind == 'switch':
            truth[WARM:] = b
        if kind == 'unknown':
            truth[WARM:] = -1
        y = np.empty_like(x)
        for j, code in enumerate(ALL):
            rows = truth.ravel() == j
            y[rows] = move(x[rows], code)
        rows = truth.ravel() < 0
        y[rows] = np.roll(x[rows].reshape(-1,16,16),1,axis=2).reshape(-1,256)
        yield kind, x+noise[0], y+noise[1], truth[WARM:]


# Binary and integer core. No simulator, angles, coordinates or motion labels.
def signature(batch):
    return [row.tobytes() for row in np.packbits(batch.transpose(1,0,2).reshape(batch.shape[1], -1), axis=1)]


def learn(x, y, cap=64):
    """Only matching, unique complete context columns justify an exact wire."""
    assert x.dtype == y.dtype == np.bool_ and x.shape == y.shape
    active = np.flatnonzero((x | y).any(axis=(0,1,3)))
    if active.size == 0:
        raise ValueError('No active channels')
    votes = Counter()
    for before, after in zip(x, y):
        a, b = signature(before[:, active]), signature(after[:, active])
        lookup = {z:i for i,z in enumerate(a)}
        if len(lookup) == len(active) and len(set(b)) == len(active) and set(a) == set(b):
            votes[tuple(lookup[z] for z in b)] += 1
    primitive = [p for p, count in votes.items() if count >= 2]
    bank = [tuple(range(len(active)))]
    known = set(bank)
    for p in bank:
        for q in primitive:
            product_map = tuple(p[i] for i in q)
            if product_map not in known:
                if len(bank) >= cap:
                    raise RuntimeError('Composition cap reached')
                known.add(product_map)
                bank.append(product_map)
    return active, np.asarray(bank, dtype=np.int32), len(primitive)


def count(a):
    return np.bitwise_count(a).sum(axis=-1, dtype=np.int32)


def evidence(x, y, active, bank):
    """Permute Boolean columns, then pack. Signed overlap divided by activity."""
    assert x.dtype == y.dtype == np.bool_
    a = x[:, active][:, bank]
    b = y[:, None, active]
    a = np.packbits(a.swapaxes(-1,-2), axis=-1)
    b = np.packbits(b.swapaxes(-1,-2), axis=-1)
    denominator = (count(a) + count(b)).sum(-1, dtype=np.int32)
    votes = count(a & b).sum(-1, dtype=np.int32)
    if a.shape[-2] == 2:
        votes -= count(a & b[..., ::-1, :]).sum(-1, dtype=np.int32)
    # Integer Dice score in [-1000,1000]. Empty evidence contributes zero.
    return (2000 * votes) // np.maximum(1, denominator)


def prior_states(scores, warm):
    # Save the entire state BEFORE adding the evidence at this time step.
    state = scores[:warm].sum(axis=0, dtype=np.int32) // warm
    forecasts = []
    for measurement in scores[warm:]:
        forecasts.append(state)
        state = (state + measurement) // 2
    return np.stack(forecasts)


def choose(state, minimum=350, margin=100):
    top = np.partition(state, -2, axis=-1)[..., -2:]
    valid = (top[...,1] >= minimum) & ((top[...,1] - top[...,0]) >= margin)
    return np.where(valid, state.argmax(-1), -1)


# Evaluation only. Ground truth is never passed to the learner or prediction rule.
def score_ids(active, bank):
    canonical = {tuple(move(np.arange(256), code)[active]):j for j,code in enumerate(ALL)}
    return np.array([canonical.get(tuple(active[p]), -2) for p in bank])


def panels(fitted, seed):
    for sigma in (.10,.25):
        for kind, left, right, truth in streams(seed, sigma):
            for bits, (active, bank, ids) in fitted.items():
                s = evidence(sensor(left,bits), sensor(right,bits), active, bank)
                states = prior_states(s.reshape(WARM+STEPS,STREAMS,-1), WARM)
                yield bits, str(sigma), kind, states, ids, truth


def calibrate(fitted):
    # Additional exploratory check. Optimize one pair of integer cutoffs per
    # encoding across BOTH noise levels on independent, labeled simulations.
    raw = {1:[], 2:[]}
    for seed in (761, 762, 763, 764, 765):
        for bits, sigma, kind, state, ids, truth in panels(fitted, seed):
            if kind not in ('switch','unknown'):
                continue
            row = state[2]
            hit = ids[row.argmax(-1)] == truth[2]
            low, high = np.partition(row, -2, axis=-1)[:, -2:].T
            raw[bits].append(np.stack((high, high-low, np.where(hit,1,-2))))
    thresholds = {}
    for bits, columns in raw.items():
        high, gap, value = np.concatenate(columns, axis=1)
        _, minimum, margin = max(
            (int(value[(high>=m) & (gap>=g)].sum()),m,g)
            for m in range(0,601,10) for g in range(10,301,10))
        thresholds[bits] = (minimum,margin)
    return thresholds


def run():
    stats, totals, cuts = [], {}, None
    for seed in SEEDS:
        x, y = examples(seed)
        rng = np.random.default_rng([94320,seed])
        idx = np.stack([rng.permutation(batch) for batch in y])
        fitted = {}
        for bits in (1,2):
            a, b = sensor(x,bits), sensor(y,bits)
            active, bank, primitive = learn(a,b)
            bad = learn(a, sensor(idx,bits))
            ids = score_ids(active,bank)
            assert sorted(ids.tolist()) == list(range(len(ALL)))
            assert bad[2] == 0
            stats.append(dict(seed=seed, bits=bits, active=len(active), primitives=primitive,
                              maps=len(bank), shuffled_primitives=bad[2]))
            fitted[bits] = active, bank, ids
        # The first learned bank is used for calibration only on new streams.
        if cuts is None:
            cuts = calibrate(fitted)
        for bits, sigma, kind, state, ids, truth in panels(fitted, seed):
            for policy, pair in [('fixed',(350,100)), ('unique_first',(-1001,1)),
                                  ('calibrated',cuts[bits])]:
                pred = choose(state, *pair)
                used = pred >= 0
                hit = used & (ids[pred] == truth)
                tally = np.stack([hit, used & ~hit, ~used]).sum(axis=-1)
                key = (policy, str(bits), sigma, kind)
                totals[key] = totals.get(key,0) + tally
    result = dict(training=stats, calibration=cuts, test={})
    for (policy, bits, sigma, kind), values in totals.items():
        assert np.all(values.sum(axis=0) == len(SEEDS)*STREAMS)
        group = result['test'].setdefault(policy,{}).setdefault(bits,{}).setdefault(sigma,{})
        group[kind] = dict(zip(['right','wrong','withheld'],values.tolist()))
    return result


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
