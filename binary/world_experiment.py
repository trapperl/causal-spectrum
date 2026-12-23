"""010. Fit separate binary world models, then freeze them for ten paired tests.

The simulator maps (current lamps, switches, button) to four new lamp bits.
Only sampled contexts and their next states are passed to fit. The model is
queried on the complete input grid before the evaluator uses any test labels.
"""
from collections import Counter
from hashlib import sha256
import json
import math
from operator import index
from time import perf_counter

import numpy as np

from night_experiment import _merge, fingerprint
import world_model


BUDGETS = (8, 16, 32, 64, 128)
DEGREES = (1, 2, 3)
NOISE = (10, 20)
HORIZONS = (1, 2, 4, 8)
T = 64
K = 4
FITS = len(BUDGETS) + len(DEGREES)-1 + len(NOISE) + 2 + 2
# Per fit compare all 16 units' masks and weights, plus every next-state
# prediction and four bit margins at all 256 contexts of each button.
COMPARISONS = FITS * (2*16*K + 5*4*256)
POPCOUNT = np.array([x.bit_count() for x in range(256)], np.int64)
WEIGHTS = 1 << np.arange(4, dtype=np.int64)
METHODS = dict(clean=('learned', 'persistence', 'nearest'),
               curve=tuple(f't{t}' for t in BUDGETS),
               degree=('d1', 'd2', 'd3'), noise=('clean', 'p10', 'p20'),
               uncertainty=('all', 'margin'), uncertainty_noisy=('all', 'margin'),
               rollout=('step1', 'step2', 'step4', 'step8', 'teacher8'),
               planning=('learned', 'blind'), change=('updated', 'frozen'),
               changed_bit=('updated', 'frozen'), stable_update=('updated', 'frozen'),
               misspecified=('d3', 'd2'), alarm=('host', 'attached', 'mismatched'))
COLUMNS = [f'{g}/{m}/{k}' for g, methods in METHODS.items() for m in methods
           for k in ('correct', 'bit_correct')]
CONTRASTS = dict(clean=(('learned', 'persistence'), ('learned', 'nearest')),
                 curve=tuple((f't{t}', f't{s}') for s, t in zip(BUDGETS, BUDGETS[1:])),
                 degree=(('d2', 'd1'), ('d2', 'd3')),
                 noise=(('clean', 'p10'), ('clean', 'p20')),
                 rollout=(('step1', 'step8'), ('teacher8', 'step8')),
                 planning=(('learned', 'blind'),), change=(('updated', 'frozen'),),
                 changed_bit=(('updated', 'frozen'),), stable_update=(('updated', 'frozen'),),
                 misspecified=(('d3', 'd2'),),
                 alarm=(('attached', 'host'), ('attached', 'mismatched')))


def _rng(base, part):
    return np.random.default_rng([89600, base, part])


def draw(base, n):
    """Generate labels, randomized disjoint panels and matched disturbance tapes."""
    base, n = index(base), index(n)
    if n <= 0:
        raise ValueError('Expected a positive number of worlds')
    def perm(part, values, shape):
        return _rng(base, part).permuted(np.broadcast_to(values, shape), axis=-1)
    # Independently assign 4 unary parities, 4 pair parities and 8 conjunctions
    # per world. Input and output inversions remove any fixed toggle preference.
    ids = perm(0, np.arange(8), (n, 4, 4, 8))
    kind = perm(1, np.repeat([0, 1, 2], [4, 4, 8]), (n, 16)).reshape(n, 4, 4, 1)
    signs = _rng(base, 2).integers(8, size=(n, 4, 4, 1))
    x = np.arange(256)
    a = ((x >> ids[..., 0, None]) ^ signs) & 1
    b = ((x >> ids[..., 1, None]) ^ (signs >> 1)) & 1
    c = (x >> ids[..., 2, None]) & 1
    toggles = np.where(kind == 0, a, np.where(kind == 1, a ^ b, a & b)) ^ (signs >> 2)
    def next_state(toggle):
        return (x & 15) ^ (toggle*WEIGHTS[:, None]).sum(axis=2)
    truth = next_state(toggles)
    higher = next_state(a ^ b ^ c ^ (signs >> 2))

    # Four switch settings are reserved in full, so even off-trajectory
    # predictions during planning and autonomous rollout are out of sample.
    switches = perm(3, np.arange(16), (n, 16))
    contexts = (16*switches[..., None]+np.arange(16)).reshape(n, 256)
    reserved = contexts[:, :64]
    permuted = perm(4, contexts[:, None, 64:], (n, 4, 192))
    noise = _rng(base, 5).integers(100, size=(n, 4, 4, T))
    changed = _rng(base, 6).integers(16, size=n)
    shifted = truth.copy()
    shifted[np.arange(n), changed//4] ^= WEIGHTS[changed % 4, None]
    return dict(truth=truth, higher=higher, shifted=shifted, changed=changed, noise=noise,
                train=permuted[:, :, :128], audit=permuted[:, :, 128:], reserved=reserved)


def _at(table, x):
    return np.take_along_axis(table, x, axis=2)


def nearest(x, y, query):
    """Nearest stored transition by Hamming distance, first observation wins ties."""
    distance = POPCOUNT[query[..., None] ^ x[:, :, None, :]]
    stored = _at(y ^ (x & 15), distance.argmin(axis=-1))
    return (query & 15) ^ stored


def score(truth, pred, queries, take=None, eligible=None, width=4):
    """Counts for exact states, individual bits and total training actions."""
    if truth.shape != pred.shape:
        raise ValueError('Unpaired outcomes')
    eligible = np.ones(truth.shape, bool) if eligible is None else eligible
    take = eligible if take is None else take & eligible
    errors = POPCOUNT[(truth ^ pred)[take]]
    answered, wrong = errors.size, int(np.count_nonzero(errors))
    bit_wrong = int(errors.sum())
    return dict(worlds=len(truth), n=truth.size, eligible=int(eligible.sum()),
                answered=answered, correct=answered-wrong, wrong=wrong,
                bits=width*answered, bit_correct=width*answered-bit_wrong,
                bit_wrong=bit_wrong, queries=queries*len(truth))


def selective(truth, pred, margins):
    """Accept half the held-out states in each world by minimum bit margin.

    The original randomized audit order resolves ties. Expected counts for a
    random half are one half of the 'all' counts, with no label-based ranking.
    """
    risk = -margins.min(axis=2).reshape(len(truth), -1)
    order = np.argsort(risk, axis=1, kind='stable')
    take = np.zeros_like(order, bool)
    np.put_along_axis(take, order[:, :order.shape[1]//2], True, axis=1)
    return dict(all=score(truth, pred, 4*T),
                margin=score(truth, pred, 4*T, take=take.reshape(truth.shape)))


def rollout(truth, pred, start, base):
    """Teacher forcing gets the true previous state only for the last transition."""
    actual = forecast = start & 15
    switches = start & 240
    rows = np.arange(len(start))[:, None]
    actions = _rng(base, 7).integers(4, size=(max(HORIZONS), *start.shape))
    result = {}
    for t, button in enumerate(actions, 1):
        if t == max(HORIZONS):
            teacher = pred[rows, button, switches | actual]
        forecast = pred[rows, button, switches | forecast]
        actual = truth[rows, button, switches | actual]
        if t in HORIZONS:
            result[f'step{t}'] = score(actual, forecast, 4*T)
    result['teacher8'] = score(actual, teacher, 4*T)
    return result


def _pairs(table, start):
    """Hold switches fixed, allowing all 16 ordered button pairs including repeats."""
    rows = np.arange(len(start))[:, None, None]
    buttons = np.arange(4)
    first = table[rows, buttons, start[..., None]]
    x = (start & 240)[..., None] | first
    second = table[rows[..., None], buttons, x[..., None]]
    return first, second.reshape(*start.shape, 16)


def planning(truth, pred, start, base):
    """Issue one attainable two-step target per eligible reserved starting state.

    Sample uniformly among valid witnesses. The planner sees only the starting
    context and target. It minimizes predicted terminal Hamming distance and
    takes the first tied plan. Both policies must execute their two presses.
    """
    first, actual = _pairs(truth, start)
    valid = ((actual != (start & 15)[..., None]) &
             (actual[..., None] != first[:, :, None, :]).all(axis=-1))
    order = _rng(base, 8).permuted(np.broadcast_to(np.arange(16), valid.shape), axis=-1)
    eligible = valid.any(axis=-1)
    witness = np.where(valid, order, -1).argmax(axis=-1)
    def outcome(action):
        return np.take_along_axis(actual, action[..., None], axis=-1)[..., 0]
    target = outcome(witness)
    _, predicted = _pairs(pred, start)
    plan = POPCOUNT[predicted ^ target[..., None]].argmin(axis=-1)
    blind = _rng(base, 9).integers(16, size=start.shape)
    return {k: score(target, outcome(action), 4*T, eligible=eligible)
            for k, action in (('learned', plan), ('blind', blind))}


def alarm_readout(features, labels):
    """Fit one linear correlation classifier per button and score the suffix.

    Scale to exact integers for reproducibility. The default attached head's
    vote coordinates have denominator 256. No query labels enter this function.
    """
    scaled = features*256
    if not np.array_equal(np.rint(scaled), scaled):
        raise ValueError('Expected multiples of 1/256')
    f = scaled.astype(np.int64)
    cut = labels.shape[-1]
    weights = ((2*labels-1)[..., None]*f[:, :, :cut]).sum(axis=2)
    return ((weights[:, :, None]*f[:, :, cut:]).sum(axis=-1) > 0).astype(np.int64)


def alarm(model, train, train_y, query, base):
    """A second model predicts a hidden majority alarm using frozen features.

    All heads receive alarm labels for the second, disjoint training prefix.
    The same data and readout are used with raw input, correct or unrelated
    forecasts. The unrelated model comes from the previous world in the block.
    """
    n = len(train)
    rng = _rng(base, 10)
    mask = 15 ^ WEIGHTS[rng.integers(4, size=(n, 1, 1))]
    invert = rng.integers(16, size=(n, 1, 1))
    def signal(y):
        return (POPCOUNT[(y ^ invert) & mask] >= 2).astype(np.int64)
    labels = signal(train_y)
    x = np.concatenate((train, query), axis=-1)
    raw = 2*((x[..., None] >> np.arange(8)) & 1)-1
    raw = np.concatenate((raw, np.ones_like(raw[..., :1])), axis=-1)
    def augmented(m):
        h = world_model.attach(m, x, raw)
        h[..., -8:-4] = 2*h[..., -8:-4]-1
        return h
    # A one-world diagnostic has no other world. Swap its button models.
    other = dict(model, **{k: np.roll(model[k], 1, axis=0 if n > 1 else 1)
                          for k in ('masks', 'weights')})
    outputs = {k: alarm_readout(h, labels) for k, h in
               [('host', raw), ('attached', augmented(model)), ('mismatched', augmented(other))]}
    return outputs, signal


def _signature(arrays):
    return fingerprint({k: [list(a.shape), sha256(np.asarray(a, '<i8').tobytes()).hexdigest()]
                        for k, a in arrays.items()})


def block(base, n, torch=None, verify=False, guard=lambda: None):
    """All training, inference and parity checks for an independent block."""
    base, n = index(base), index(n)
    guard()
    w = draw(base, n)
    train, query, truth = w['train'], w['audit'], w['truth']
    train_y, actual = _at(truth, train), _at(truth, query)
    grid = np.broadcast_to(np.arange(256), (n, 4, 256)).copy()
    signatures = dict(panel=_signature(w))
    totals, times, count = {}, {}, 0

    def timed(name, fn, *args):
        guard()
        if torch is not None:
            torch.cuda.synchronize()
        start = perf_counter()
        out = fn(*args)
        if torch is not None:
            torch.cuda.synchronize()
        times[name] = perf_counter()-start
        return out

    def run(name, x, y, degree=2):
        nonlocal count
        model = timed('fit_'+name, world_model.fit, x, y, degree, K, torch)
        pred, margin = timed('inference_'+name, world_model.predict_with_margin, model, grid, torch)
        outputs = dict(masks=model['masks'], weights=model['weights'], pred=pred, margin=margin)
        if verify and torch is not None:
            guard()
            ref = world_model.fit(x, y, degree, K)
            states, scores = world_model.predict_with_margin(ref, grid)
            expected = dict(masks=ref['masks'], weights=ref['weights'], pred=states, margin=scores)
            for k in expected:
                np.testing.assert_array_equal(outputs[k], expected[k], strict=True, err_msg=name+'/'+k)
        count += sum(a.size for a in outputs.values())
        signatures[name] = _signature(outputs)
        return model, pred, np.take_along_axis(margin, query[:, :, None, :], axis=-1)

    # 1–3. Same held-out contexts across all prefix budgets and model degrees.
    x, y = train[:, :, :T], train_y[:, :, :T]
    totals['curve'] = {}
    for t in BUDGETS:
        fitted, table, margins = run(str(t), train[:, :, :t], train_y[:, :, :t])
        totals['curve'][f't{t}'] = score(actual, _at(table, query), 4*t)
        if t == T:
            clean, clean_margin = table, margins
            frozen_model = fitted
            first = dict(fitted, masks=fitted['masks'][:1], weights=fitted['weights'][:1])
            saved = json.loads(world_model.dumps(first))
    clean_pred = _at(clean, query)
    full = totals['curve'][f't{T}']
    totals['clean'] = dict(learned=full, persistence=score(actual, query & 15, 0),
                           nearest=score(actual, nearest(x, y, query), 4*T))
    totals['degree'] = dict(d2=full)
    for d in (1, 3):
        _, table, _ = run(f'degree{d}', x, y, d)
        totals['degree'][f'd{d}'] = score(actual, _at(table, query), 4*T)

    # 4–5. Nested training corruption. Always score against clean withheld states.
    totals['uncertainty'] = selective(actual, clean_pred, clean_margin)
    totals['noise'] = dict(clean=full)
    for level in NOISE:
        flips = ((w['noise'] < level)*WEIGHTS[:, None]).sum(axis=2)
        _, table, margins = run(f'noise{level}', x, y ^ flips)
        forecast = _at(table, query)
        totals['noise'][f'p{level}'] = score(actual, forecast, 4*T)
        if level == 20:
            totals['uncertainty_noisy'] = selective(actual, forecast, margins)

    # 6–7. New switch settings throughout the multi-step evaluations.
    totals['rollout'] = timed('rollout', rollout, truth, clean, w['reserved'], base)
    totals['planning'] = timed('planning', planning, truth, clean, w['reserved'], base)

    # 8. A scheduled refit sees 64 new examples per button. An identical refit
    # on stationary data controls for sampling variation. No change labels enter.
    fresh = train[:, :, T:]
    for group, target in (('change', w['shifted']), ('stable_update', truth)):
        _, table, _ = run(group, fresh, _at(target, fresh))
        new_truth, updated = _at(target, query), _at(table, query)
        totals[group] = dict(updated=score(new_truth, updated, 8*T),
                             frozen=score(new_truth, clean_pred, 4*T))
        if group == 'change':
            unit = w['changed']
            def bit(a):
                return (a[np.arange(n), unit//4] >> (unit % 4)[:, None]) & 1
            totals['changed_bit'] = dict(updated=score(bit(new_truth), bit(updated), 8*T, width=1),
                                         frozen=score(bit(new_truth), bit(clean_pred), 4*T, width=1))

    # 9. Matched positive control for a basis missing every true triple parity.
    high = w['higher']
    totals['misspecified'] = {}
    for d in (2, 3):
        _, table, _ = run(f'triple{d}', x, _at(high, x), d)
        totals['misspecified'][f'd{d}'] = score(_at(high, query), _at(table, query), 4*T)
    # 10. CPU host attachment uses the actual trained model and public API.
    predictions, signal = timed('alarm', alarm, frozen_model, fresh, train_y[:, :, T:],
                                query, base)
    signatures['alarm'] = _signature(predictions)
    target = signal(actual)
    totals['alarm'] = {k: score(target, v, 8*T, width=1) for k, v in predictions.items()}
    if count != n*COMPARISONS:
        raise AssertionError('Unexpected number of model outputs')
    scores = [totals[g][m][k] for g, methods in METHODS.items() for m in methods
              for k in ('correct', 'bit_correct')]
    return dict(base=base, per_condition=n, comparisons=count, model=saved,
                signatures=signatures, totals=totals, scores=scores), times


def blank():
    return dict(completed=0, signatures=[], totals={}, scores=[], paired={})


def _pair(p, name, field, diff, scale):
    row = p['paired'].setdefault(name, {}).setdefault(field, Counter())
    row.update(blocks=1, n=scale, gain=diff, squares=diff**2,
               wins=int(diff > 0), ties=int(diff == 0))


def accumulate(progress, record):
    progress['completed'] += 1
    progress['signatures'].append(fingerprint(record))
    progress['scores'].append(record['scores'])
    totals = record['totals']
    _merge(progress['totals'], totals)
    for g, pairs in CONTRASTS.items():
        for left, right in pairs:
            a, b = totals[g][left], totals[g][right]
            if any(a[k] != b[k] for k in ('worlds', 'n', 'answered', 'bits')):
                raise ValueError('Unmatched comparison')
            name = f'{g}/{left}-{right}'
            width = 1 if g in ('changed_bit', 'alarm') else 4
            # Every reserved start contributes to this paired score, including
            # starts with no eligible goal. Conditional success is in rates.
            for field, scale in (('correct', a['n']), ('bit_correct', width*a['n'])):
                _pair(progress, name, field, a[field]-b[field], scale)
    for g in ('uncertainty', 'uncertainty_noisy'):
        a, b = totals[g]['margin'], totals[g]['all']
        if 2*a['answered'] != b['answered']:
            raise ValueError('Margin coverage differs from one half')
        for field, size in (('correct', 'answered'), ('bit_correct', 'bits')):
            _pair(progress, g+'/margin-random', field, 2*a[field]-b[field], b[size])


def _paired(row):
    b, n = row['blocks'], row['n']
    se = math.sqrt((b*row['squares']-row['gain']**2)/(b-1))/n if b > 1 else None
    return dict(gain=round(row['gain']/n, 8), se=None if se is None else round(se, 8),
                wins=row['wins'], ties=row['ties'], blocks=b)


def rates(t):
    def ratio(a, b):
        return round(a/b, 8) if b else None
    return dict(coverage=ratio(t['answered'], t['eligible']),
                exact=ratio(t['correct'], t['answered']),
                bit_accuracy=ratio(t['bit_correct'], t['bits']),
                queries_per_world=ratio(t['queries'], t['worlds']))


def summarize(progress):
    totals = progress['totals']
    random_half = {}
    for g in ('uncertainty', 'uncertainty_noisy'):
        if g in totals:
            t = totals[g]['all']
            random_half[g] = dict(answered=t['answered']//2, expected_correct=t['correct']/2,
                                  expected_wrong=t['wrong']/2, expected_bit_correct=t['bit_correct']/2)
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                score_columns=COLUMNS, block_digests=progress['signatures'],
                block_scores=progress['scores'], budgets=list(BUDGETS), default_samples=T,
                features_per_bit=K, noise_percent=list(NOISE), horizons=list(HORIZONS),
                totals=totals, random_half=random_half,
                rates={g: {m: rates(t) for m, t in arms.items()} for g, arms in totals.items()},
                paired={g: {k: _paired(v) for k, v in row.items()}
                        for g, row in progress['paired'].items()})
