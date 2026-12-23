"""008. Can selective row answers localize errors within a workbook?"""
from collections import Counter
from hashlib import sha256
from time import perf_counter

import numpy as np

from bound_bank import library
from bound_experiment import OFFSETS, paired
from night_experiment import _merge, fingerprint
from row_policy import (PRICE, PROBES, ROWS, SCALE, UNRESOLVED, WRONG, actions,
                        cost16, develop, fit_risk, geometry, predict_risk)
from row_search import trace
from trust_world import groups, make

METHODS = ('local', 'whole', 'random', 'agreement', 'always', 'decline',
           'no_geometry', 'local_fixed', 'whole_fixed')
HEADLINES = ('loss16', 'answered', 'wrong', 'questions', 'exact')
COLUMNS = [f'all/{method}/{field}' for method in METHODS for field in HEADLINES]

CONTRASTS = (('local', 'whole'), ('local', 'random'), ('local', 'agreement'),
             ('local', 'always'), ('local', 'decline'), ('local', 'no_geometry'),
             ('local', 'local_fixed'), ('whole', 'whole_fixed'))
UNIT = 1_000_000


def signature(arrays):
    """Use contiguous little-endian integers for a platform-independent replay."""
    return fingerprint({k: [list(v.shape), sha256(np.asarray(v, '<i8').tobytes()).hexdigest()]
                        for k, v in arrays.items()})


def twins(phase, n):
    names = groups(phase)

    def rows(name):
        i = names.index(name)
        return slice(i*n, (i+1)*n)
    return rows('twin_a'), rows('twin_b')


def panel(seed, n, phase, torch, verify, guard):
    w = make(seed, n, phase)
    public = {k: w[k] for k in ('available', 'demos', 'observed', 'order')}
    h = trace(public, torch, verify, guard)
    comparisons = sum(v.size for v in h.values())
    h['geometry'] = geometry(public, h)
    a, b = twins(phase, n)
    if any(not np.array_equal(v[a], v[b]) for v in h.values()):
        raise AssertionError('Identical evidence produced different histories')
    return h, w['truth'], comparisons


def errors(h, truth):
    actual = np.take_along_axis(truth, h['hidden'], axis=1)
    return h['pred'] != actual[:, None, :]


def matched_whole(risk, requested, misses):
    """Accept whole workbooks in ascending risk, randomizing the tied boundary.

    Return the exact numerator and denominator of expected mistakes. Expected
    coverage equals the selective policy's realized coverage in this block.
    Ranking and acceptance probabilities are independent of the labels.
    """
    if requested == 0:
        return 0, 1
    score = risk.sum(axis=1)
    boundary = np.sort(score)[(requested-1)//ROWS]
    take = score < boundary
    tied = score == boundary
    left = requested - ROWS*int(take.sum())
    den = ROWS*int(tied.sum())
    return int(misses[take].sum())*den + left*int(misses[tied].sum()), den


def calibration(risk, wrong):
    """Audit all proposed rows at the actual stop, including rejected rows."""
    bins = risk//1000
    out = {}
    for j in range(11):
        hit = bins == j
        out[str(j)] = dict(n=int(hit.sum()), errors=int(wrong[hit].sum()),
                           risk_sum=int(risk[hit].sum()),
                           squared=int(((risk[hit]-SCALE*wrong[hit])**2).sum()))
    return out


def evaluate(h, choices, risk, truth, n):
    names = np.repeat(groups('test'), n)
    masks = dict(all=slice(None), feasible=slice(0, 4*n), twins=slice(6*n, 8*n),
                 novel=np.isin(names, ('unseen', 'median', 'distance')))
    masks.update({g: names == g for g in groups('test') if not g.startswith('twin_')})
    totals = {g: {} for g in masks}
    a, b = twins('test', n)
    idx = np.arange(len(truth))
    actual = np.take_along_axis(truth, h['hidden'], axis=1)
    differing = actual[a] != actual[b]
    if not differing.any(axis=1).all():
        raise AssertionError('Twin pair has no hidden disagreement')
    twin_stats = {}
    bank = library()[0]
    diagnostics = {}
    for key in METHODS:
        t, mask = choices[key]
        if not (np.array_equal(t[a], t[b]) and np.array_equal(mask[a], mask[b])):
            raise AssertionError('Identical histories received different actions')
        wrong = h['pred'][idx, t] != actual
        mistakes = (mask & wrong).sum(axis=1)
        count = mask.sum(axis=1)
        complete = count == ROWS
        exact = (bank[h['winner'][idx, t]] == truth).all(axis=1)
        # The separate exact audit only accepts a full recipe. Partial
        # answers count as deferrals when reproducing the 007 scoring rule.
        values = dict(n=np.ones_like(t), answered=count, correct=count-mistakes,
                      wrong=mistakes, declined=ROWS-count, any_error=mistakes > 0,
                      full=complete, partial=(count > 0) & ~complete, empty=count == 0,
                      exact=complete & exact, candidate_exact=exact, questions=t,
                      formula_loss=PRICE*t + np.where(complete, WRONG*(~exact), UNRESOLVED),
                      loss16=cost16(mask, wrong) + ROWS*PRICE*t)
        for g, subset in masks.items():
            totals[g][key] = {k: int(v[subset].sum()) for k, v in values.items()}

        # Count BOTH members. A third value can be wrong for both twins.
        twin_stats[key] = {}
        for label, subset in [('differ', differing), ('agree', ~differing)]:
            take = mask[a] & subset
            bad = int(wrong[a][take].sum() + wrong[b][take].sum())
            if label == 'differ' and bad < int(take.sum()):
                raise AssertionError('Incompatible twins beat the observable limit')
            twin_stats[key][label] = dict(rows=2*int(subset.sum()), answered=2*int(take.sum()),
                                          wrong=bad)

        if key == 'local':
            # Hold questions and the recipe fixed. Random selection within
            # each workbook gives E[wrong] = accepted * potential wrong / 16.
            at_stop = risk[idx, t]
            diagnostics['calibration'] = calibration(at_stop, wrong)
            potential = wrong.sum(axis=1)
            num, den = matched_whole(at_stop, int(count.sum()), potential)
            diagnostics['matched'] = dict(whole_num=num, whole_den=den,
                                           random_num=int(count @ potential), random_den=ROWS)
    return totals, twin_stats, diagnostics


def block(base, n, torch=None, verify=False, guard=lambda: None):
    times, signatures = {}, {}
    comparisons = 0

    def draw(phase, offset):
        nonlocal comparisons
        guard()
        h, truth, count = panel(base+offset, n, phase, torch, verify, guard)
        comparisons += count
        signatures[phase] = signature(h)
        return h, truth

    start = perf_counter()
    h, truth = draw('train', OFFSETS[0])
    wrong = errors(h, truth)
    models = dict(local=fit_risk(h, wrong), no_geometry=fit_risk(h, wrong, False))
    signatures['models'] = signature(models)
    times['training'] = perf_counter()-start
    start = perf_counter()
    h, truth = draw('dev', OFFSETS[1])
    policies, budgets = develop(h, models, errors(h, truth))
    signatures['policies'] = signature(policies)
    times['development'] = perf_counter()-start
    start = perf_counter()
    h, truth = draw('test', OFFSETS[2])
    rng = np.random.default_rng([89401, base+OFFSETS[2]])
    priority = rng.permuted(np.broadcast_to(np.arange(ROWS), h['hidden'].shape), axis=1)
    a, b = twins('test', n)
    priority[b] = priority[a]
    choices = actions(h, models, policies, budgets, priority)
    signatures['actions'] = signature({f'{k}/{j}': v for k, pair in choices.items()
                                       for j, v in enumerate(pair)})
    totals, twin_stats, diagnostics = evaluate(
        h, choices, predict_risk(h, models['local']), truth, n)
    scores = [totals['all'][m][k] for m in METHODS for k in HEADLINES]
    record = dict(base=base, per_condition=n, comparisons=comparisons, signatures=signatures,
                  budgets=budgets, totals=totals, twin_stats=twin_stats, scores=scores,
                  **diagnostics)
    times['audit'] = perf_counter()-start
    return record, times

def blank():
    return dict(completed=0, signatures=[], scores=[], totals={}, twin_stats={},
                calibration={}, paired={}, matched=[], budgets={})


def add_pair(store, name, metric, delta, size):
    # Blocks are equally sized. "size" includes the unit conversion so
    # the published gain and standard error have the same native units.
    row = store.setdefault(name, {}).setdefault(metric, Counter())
    row.update(blocks=1, n=size, gain=delta, squares=delta**2,
               wins=int(delta > 0), ties=int(delta == 0))


def accumulate(progress, record):
    progress['completed'] += 1
    progress['signatures'].append(fingerprint(record))
    progress['scores'].append(record['scores'])
    progress['matched'].append(record['matched'])
    _merge(progress['totals'], record['totals'])
    _merge(progress['twin_stats'], record['twin_stats'])
    for key, counts in record['calibration'].items():
        progress['calibration'].setdefault(key, Counter()).update(counts)
    for m, budget in record['budgets'].items():
        progress['budgets'].setdefault(m, Counter()).update([str(budget)])

    for group, methods in record['totals'].items():
        for a, b in CONTRASTS:
            first, other = methods[a], methods[b]
            name = f'{group}/{a}-{b}'
            if first['n'] != other['n']:
                raise ValueError('Unmatched workbooks')
            for field in ('loss16', 'wrong', 'answered', 'questions', 'any_error', 'exact'):
                gain = first[field]-other[field]
                if field not in ('answered', 'exact'):
                    gain = -gain
                scale = ROWS if field in ('loss16', 'wrong', 'answered') else 1
                metric = 'cost' if field == 'loss16' else field
                add_pair(progress['paired'], name, metric, gain, first['n']*scale)

    # Matched coverage in expectation, with identical stops and forecasts.
    # Round expected counts to one millionth of a row only for paired SEs.
    match = record['matched']
    local = record['totals']['all']['local']
    for m in ('random', 'whole'):
        den = match[m+'_den']
        expected = (match[m+'_num']*UNIT + den//2)//den
        delta = expected - local['wrong']*UNIT
        add_pair(progress['paired'], 'matched/local-'+m, 'wrong', delta,
                 local['n']*ROWS*UNIT)


def rates(v):
    def ratio(num, den):
        return round(num/den, 8) if den else None
    n = v['n']
    return dict(cost=ratio(v['loss16'], ROWS*n), coverage=ratio(v['answered'], ROWS*n),
                answered_accuracy=ratio(v['correct'], v['answered']),
                mean_questions=ratio(v['questions'], n), any_error=ratio(v['any_error'], n),
                full=ratio(v['full'], n), partial=ratio(v['partial'], n),
                empty=ratio(v['empty'], n), exact_submissions=ratio(v['exact'], n),
                exact_when_submitted=ratio(v['exact'], v['full']),
                candidate_exact=ratio(v['candidate_exact'], n),
                formula_cost=ratio(v['formula_loss'], n))


def summarize(progress):
    matched = {}
    if progress['completed']:
        local = progress['totals']['all']['local']
        for m in ('random', 'whole'):
            expected = sum(x[m+'_num']/x[m+'_den'] for x in progress['matched'])
            matched[m] = dict(answered=local['answered'], expected_wrong=round(expected, 6),
                              accuracy=(round(1-expected/local['answered'], 8)
                                        if local['answered'] else None))
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                score_columns=COLUMNS, block_digests=progress['signatures'],
                block_scores=progress['scores'], offsets=list(OFFSETS), audit_rows=ROWS,
                wrong_cost=WRONG, defer_cost=UNRESOLVED, query_cost=PRICE,
                max_queries=PROBES, risk_scale=SCALE, fixed_budgets=progress['budgets'],
                matched=matched, matched_blocks=progress['matched'],
                twin_stats=progress['twin_stats'], calibration=progress['calibration'],
                totals=progress['totals'],
                rates={g: {k: rates(v) for k, v in methods.items()}
                       for g, methods in progress['totals'].items()},
                paired={g: {k: paired(v) for k, v in row.items()}
                        for g, row in progress['paired'].items()})
