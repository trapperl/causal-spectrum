"""011. Same learned transitions for order selection, tracking, planning and vision."""
from collections import Counter
from hashlib import sha256
import json
import math
from operator import index
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

import bridge_control as control
import bridge_fit
from night_experiment import _merge, fingerprint
import world_model as wm

# The existing JEPA package lives beside binary/, including in a detached checkout.
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

T = 64
Q = 48
COMPARISONS = bridge_fit.comparisons(T)
FAMILIES = ('single', 'pair_parity', 'pair_and', 'triple_parity', 'majority')
CANDIDATES = bridge_fit.NAMES + ('pooled', 'adaptive')
VISION = ('visible', 'dim', 'hidden')
HEADS = ('host', 'attached', 'mismatched', 'bare', 'decoded')
PANEL = ('audit', 'audit_bits', 'reserved', 'reserved_bits')
TRACK = ('tracking', 'tracking_noisy', 'tracking_bits', 'tracking_noisy_bits')
PLAN = ('planning', 'planning_exact')
CORE = {**dict.fromkeys(PANEL, CANDIDATES), **dict.fromkeys(TRACK, control.TRACKING),
        'forecast': tuple(f'step{i}' for i in control.HORIZONS),
        **dict.fromkeys(PLAN, control.PLANNING)}
NEURAL = {**dict.fromkeys(VISION, HEADS), **{v+'_bits': HEADS for v in VISION}, 'decoder': VISION}
CORE_COLUMNS = [f'{g}/{arm}' for g, arms in CORE.items() for arm in arms]
COLUMNS = CORE_COLUMNS + [f'{g}/{arm}' for g, arms in NEURAL.items() for arm in arms]
CONTRASTS = {
    **dict.fromkeys(PANEL, [('adaptive', m) for m in CANDIDATES if m != 'adaptive']),
    **dict.fromkeys(TRACK, [('filtered', m) for m in control.TRACKING if m != 'filtered']),
    **dict.fromkeys(PLAN, [('dp', 'myopic'), ('dp', 'blind'), ('dp', 'open_loop'),
                          ('truth', 'dp'), ('partial_dp', 'partial_myopic'),
                          ('partial_dp', 'last_seen'), ('dp', 'partial_dp')]),
    'forecast': [('step1', 'step16')],
    **dict.fromkeys([g for g in NEURAL if g != 'decoder'],
                    [('attached', m) for m in HEADS if m != 'attached'])}
BITS = 1 << np.arange(4)
COUNTS = np.array([i.bit_count() for i in range(16)])


def draw(base, n):
    """Build an independent panel. Only training and observed enter selection."""
    n, base = index(n), index(base)
    if n < 2:
        raise ValueError('Need at least two independent worlds for mismatched attachments')

    def rng(part):
        return np.random.default_rng([11900, base, part])

    def perm(part, source, shape):
        return rng(part).permuted(np.broadcast_to(source, shape), axis=-1)

    # Individual button-lamp rules are mixed within a machine. No family IDs,
    # signs or clean outcomes are made available to model selection.
    ids = perm(0, np.arange(8), (n, 4, 4, 8))
    family = rng(1).integers(len(FAMILIES), size=(n, 4, 4))
    signs = rng(2).integers(16, size=(n, 4, 4, 1))
    grid = np.arange(256)
    a, b, c = [((grid >> ids[..., j, None]) ^ (signs >> j)) & 1 for j in range(3)]
    toggle = np.choose(family[..., None], [a, a ^ b, a & b, a ^ b ^ c, (a+b+c >= 2)])
    truth = (grid & 15) ^ (((toggle ^ (signs >> 3))*BITS[:, None]).sum(axis=2))

    settings = perm(3, np.arange(16), (n, 16))
    all_x = (settings[..., None]*16+np.arange(16)).reshape(n, 256)
    panel = perm(4, all_x[:, None, 64:], (n, 4, 192))
    training, query = panel[:, :, :T], panel[:, :, T:T+Q]
    flips = rng(5).integers(20, size=(n, 4, 4, T)) == 0
    observed = np.take_along_axis(truth, training, axis=2) ^ (BITS[:, None]*flips).sum(axis=2)
    return dict(training=training, observed=observed, query=query, reserved=all_x[:, :64],
                family=family, truth=truth)


def _signature(a):
    return sha256(np.asarray(a, dtype='<i8').tobytes()).hexdigest()


def _score(totals, name, target, pred):
    if pred.shape != target.shape or pred.dtype.kind not in 'iu' or pred.min() < 0 or pred.max() > 15:
        raise ValueError('Invalid forecast')
    errors = COUNTS[target ^ pred]
    totals[name] = dict(correct=int((errors == 0).sum()), n=int(errors.size))
    return dict(correct=int(4*errors.size-errors.sum()), n=int(4*errors.size))


def _scores(groups, totals):
    if set(groups) != set(totals) or any(set(arms) != set(totals[g]) for g, arms in groups.items()):
        raise ValueError('Missing or unexpected policy')
    values = [totals[g][m] for g, arms in groups.items() for m in arms]
    if any(not 0 <= v['correct'] <= v['n'] or v['n'] <= 0 for v in values):
        raise ValueError('Invalid scores')
    return [int(v['correct']) for v in values]


def core(base, panel, torch=None, verify=False, guard=lambda: None):
    """Freeze all fitted models before reading evaluation settings or answers."""
    result, times = bridge_fit.select(panel['training'], panel['observed'], torch, verify, guard)
    tables = result['tables']
    picked = tables['adaptive']
    saved = result['model'].copy()
    for key in ('masks', 'weights'):
        saved[key] = saved[key][:1]
    first = json.loads(wm.dumps(saved))
    totals = {}
    for name, q in [('audit', panel['query']),
                    ('reserved', np.broadcast_to(panel['reserved'][:, None], picked.shape[:2]+(64,)))]:
        truth = np.take_along_axis(panel['truth'], q, axis=2)
        totals[name], totals[name+'_bits'] = {}, {}
        for arm, table in tables.items():
            pred = np.take_along_axis(table, q, axis=2)
            totals[name+'_bits'][arm] = _score(totals[name], arm, truth, pred)
    guard()
    start = perf_counter()
    totals.update(control.run(base, panel['truth'], picked, panel['reserved'], guard))
    times['control'] = perf_counter()-start
    counts = np.zeros((len(FAMILIES), len(bridge_fit.NAMES)), np.int64)
    np.add.at(counts, (panel['family'], result['choice']), 1)
    signatures = dict(panel={k: _signature(a) for k, a in panel.items()},
                      forecasts={k: _signature(a) for k, a in tables.items()},
                      validation=_signature(result['errors']), choices=_signature(result['choice']),
                      parameters={k: _signature(result['model'][k]) for k in ('masks', 'weights')})
    record = dict(base=base, comparisons=result['comparisons'], signatures=signatures,
                  choices=counts.tolist(), scores=_scores(CORE, totals), totals=totals)
    return record, first, picked, times


def block(base, n, steps, torch=None, verify=False, guard=lambda: None, *, export=None):
    import bridge_jepa

    guard()
    panel = draw(base, n)
    data, first, tables, times = core(base, panel, torch, verify, guard)
    guard()
    predictions, info, elapsed = bridge_jepa.run(
        base, panel['training'], panel['observed'], panel['query'], tables, steps, guard,
        export=export)
    times.update(elapsed)
    target = np.take_along_axis(panel['truth'], panel['query'], axis=2)
    totals = dict(decoder={})
    for condition in VISION:
        row = info['decoder'][condition]
        totals['decoder'][condition] = dict(correct=int(row['correct']), n=int(row['total']))
        totals[condition], totals[condition+'_bits'] = {}, {}
        for arm, pred in predictions[condition].items():
            bits = _score(totals[condition], arm, target, np.asarray(pred))
            totals[condition+'_bits'][arm] = bits
    neural = dict(totals=totals, info=info, scores=_scores(NEURAL, totals))
    return dict(base=base, per_condition=n, steps=steps, comparisons=data['comparisons'],
                model=first, core=data, neural=neural, scores=data['scores']+neural['scores']), times


def blank():
    return dict(completed=0, signatures=[], scores=[], neural=[], totals={}, paired={},
                choices=np.zeros((len(FAMILIES), len(bridge_fit.NAMES)), np.int64))


def accumulate(progress, record):
    data, neural = record['core'], record['neural']
    totals = dict(**data['totals'], **neural['totals'])
    scores = _scores(CORE, data['totals']) + _scores(NEURAL, neural['totals'])
    if scores != record['scores']:
        raise ValueError('Block counts do not agree')
    for g, pairs in CONTRASTS.items():
        for left, right in pairs:
            a, b = totals[g][left], totals[g][right]
            key = f'{g}/{left}-{right}'
            stat = progress['paired'].setdefault(key, Counter())
            if a['n'] != b['n'] or (stat and stat['n'] != stat['blocks']*a['n']):
                raise ValueError('Unmatched block counts')
            delta = a['correct'] - b['correct']
            stat.update(blocks=1, gain=delta, squares=delta**2, n=a['n'],
                        wins=int(delta > 0), ties=int(delta == 0))
    _merge(progress['totals'], totals)
    progress['completed'] += 1
    progress['scores'].append(scores)
    progress['neural'].append(neural['info'])
    progress['signatures'].append(fingerprint(data))
    progress['choices'] += data['choices']


def _paired(row):
    blocks, n = row['blocks'], row['n']
    se = math.sqrt((blocks*row['squares']-row['gain']**2)/(blocks-1))/n if blocks > 1 else None
    return dict(gain=round(row['gain']/n, 8), se=None if se is None else round(se, 8),
                wins=row['wins'], ties=row['ties'], blocks=blocks)


def summarize(progress):
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                block_digests=progress['signatures'], score_columns=COLUMNS,
                block_scores=progress['scores'], totals=progress['totals'],
                neural=progress['neural'], selection=dict(rows=list(FAMILIES),
                    columns=list(bridge_fit.NAMES), counts=progress['choices'].tolist()),
                rates={g: {m: round(t['correct']/t['n'], 8) for m, t in arms.items()}
                       for g, arms in progress['totals'].items()},
                paired={name: _paired(row) for name, row in progress['paired'].items()})
