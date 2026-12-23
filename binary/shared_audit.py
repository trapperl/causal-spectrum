"""070–072. Recompute aggregate arithmetic without loading data or refitting tables."""
from math import isclose, isfinite, sqrt
from statistics import mean, stdev

import numpy as np

import shared_digits
import shared_letters
import shared_sand


def _check(ok, field):
    if not ok:
        raise ValueError('Inconsistent '+field)


def _close(value, expected):
    _check(type(value) in (int, float) and isfinite(value)
           and isclose(value, expected, rel_tol=0, abs_tol=1e-12), 'reported statistic')


def _counts(values, shape, n):
    a = np.asarray(values)
    _check(a.shape == shape and a.dtype.kind in 'iu' and a.min() >= 0 and a.max() <= n,
           'counts')
    return a.astype(np.int64)


def _pair(row, deltas, sand=False):
    d = list(map(float, deltas))
    gain, se = mean(d), stdev(d)/sqrt(len(d))
    _close(row['gain'], gain)
    _close(row['se'], se)
    if sand:
        _check(row['supported'] == (gain > 2*se) and row['adverse'] == (gain < -2*se),
               'direction')
    else:
        _check(row['n'] == len(d) and row['better'] == sum(v > 0 for v in d)
               and row['worse'] == sum(v < 0 for v in d), 'document signs')
    return gain > 2*se


def _digits(stage, r):
    train, n = shared_digits.SIZES[stage]
    full = stage == 'full'
    _check((r['train'], r['test']) == (train, n)
           and r['dataset'] == ('MNIST' if full else 'synthetic IDX fixture'), 'digit split')
    controls = {'single', 'shuffled', 'centroid'}
    _check(r['methods'].keys() == controls | {'joint'} and r['paired_vs_joint'].keys() == controls,
           'digit methods')
    totals, correct, beats = [], {}, {}
    for name, m in r['methods'].items():
        cm = _counts(m['confusion_truth_by_prediction'], (10, 10), n)
        totals.append(cm.sum(1).tolist())
        correct[name] = int(cm.trace())
        _check(cm.sum() == n and m['correct'] == correct[name] and totals[-1] == totals[0],
               'confusion matrix')
        _close(m['accuracy'], correct[name]/n)
    joint = correct['joint']
    for key, row in r['paired_vs_joint'].items():
        a, b = _counts([row['joint_only'], row['control_only']], (2,), n).tolist()
        _check(0 <= joint-a == correct[key]-b and joint+b <= n, 'discordant digit counts')
        gain = (a-b)/n
        se = sqrt((n*(a+b)-(a-b)**2)/(n*n*(n-1)))
        _close(row['gain'], gain)
        _close(row['se'], se)
        beats[key] = gain > 2*se
    return dict(at_least_85=joint/n >= .85, stretch_90=joint/n >= .90,
                beats_controls=beats, passed=joint/n >= .85 and all(beats.values()))


def _letters(stage, r):
    names, train, n = r['test_files'], r['train_files'], r['test']
    full = stage == 'full'
    sizes = {'smoke': (4, 2), 'pilot': (12, 4), 'full': (71, 10)}
    _check((len(train), len(names)) == sizes[stage] and r['train'] > 0 and n > 0
           and len(set(train+names)) == len(train+names) and r['teacher_forcing'] is True
           and not set(train).intersection(shared_letters.HOLDOUT)
           and (tuple(names) == shared_letters.HOLDOUT if full
                else not set(names).intersection(shared_letters.HOLDOUT)), 'text split')
    for width in (8, 32):
        overlap = r['context_overlap'][str(width)]
        _check(0 <= overlap['matched'] <= overlap['eligible'] == n-len(names)*(width-8),
               'text context counts')
    novel = n-r['context_overlap']['8']['matched']
    controls = {'single', 'shuffled', 'unigram', 'trigram'}
    _check(r['methods'].keys() == controls | {'joint'} and r['paired_vs_joint'].keys() == controls
           and r['family_sensitivity'].keys() == (controls if full else set()), 'text methods')
    counts, errors, beats = [], {}, {}
    for key, m in r['methods'].items():
        docs = [m['documents'][f] for f in names]
        sizes = [d['n'] for d in docs]
        counts.append(sizes)
        pooled = m['pooled']
        _check(m['documents'].keys() == set(names) and sum(sizes) == pooled['n'] == n
               and counts[-1] == counts[0] and sum(d['correct'] for d in docs) == pooled['correct']
               and (m['novel']['n'] == novel if novel else m['novel'] is None), 'text counts')
        for d in docs+[pooled]+([m['novel']] if novel else []):
            _check(0 <= d['correct'] <= d['n'] and 0 <= d['bits_per_char'] < 64, 'text scores')
            _close(d['accuracy'], d['correct']/d['n'])
        errors[key] = np.array([d['bits_per_char'] for d in docs])
        _close(pooled['bits_per_char'], np.average(errors[key], weights=sizes))
    for key in controls:
        delta = errors[key]-errors['joint']
        beats[key] = _pair(r['paired_vs_joint'][key], delta)
        if full:
            _pair(r['family_sensitivity'][key], delta.reshape(-1, 2).mean(1))
    below = r['methods']['joint']['pooled']['bits_per_char'] < 3
    return dict(below_three=below, beats_controls=beats, passed=below and all(beats.values()))


def _sand(stage, r):
    train, width, count, side, steps = shared_sand.SIZES[stage]
    total = count*side**2*steps
    _check((r['train_boards'], r['train_side'], r['test_boards'], r['test_side'], r['steps'])
           == shared_sand.SIZES[stage] and r['train'] == train*width**2 and r['test'] == total
           and 0 < r['divergent_cells'] <= total, 'sand sizes')
    controls = {'single', 'shuffled', 'persistence'}
    _check(r['paired_vs_joint'].keys() == controls
           and r['methods'].keys() == r['swap'].keys() == {'right', 'left'}, 'sand controls')
    scores, same = {}, {}
    for law, group in r['methods'].items():
        _check(group.keys() == controls | {'joint', 'mirror'}, 'sand methods')
        scores[law] = {}
        for key, m in group.items():
            b = m['by_board']
            hit, union, changed = [_counts(b[k], (count,), total//count)
                                   for k in ('correct_changes', 'union', 'actual_changes')]
            _check((changed > 0).all() and (hit <= changed).all() and (changed <= union).all()
                   and b['actual_changes'] == group['joint']['by_board']['actual_changes']
                   and m['exact_boards'] == int((hit == union).sum()), 'board counts')
            scores[law][key] = hit/union
            _close(m['change_iou'], (hit/union).mean())
            _close(m['changed_accuracy'], hit.sum()/changed.sum())
            colors = _counts(m['actual_by_color'], (3,), total)
            hits = _counts(m['correct_by_color'], (3,), total)
            # A pixel is wrong exactly when it belongs to the union but is not a correct change.
            _check(colors.sum() == total and (colors > 0).all() and (hits <= colors).all()
                   and total-hits.sum() == (union-hit).sum(), 'color counts')
            _close(m['pixel_accuracy'], hits.sum()/total)
            _close(m['macro_recall'], (hits/colors).mean())
            d = m['divergent_correct']
            _check(0 <= d <= r['divergent_cells'] and
                   same.setdefault(key, hits.sum()-d) == hits.sum()-d, 'shared cell counts')
    a, b = scores['right'], scores['left']
    gains = [_pair(r['paired_vs_joint'][k], a['joint']-a[k], True) for k in controls]
    right = _pair(r['swap']['right'], a['joint']-a['mirror'], True)
    left = _pair(r['swap']['left'], b['mirror']-b['joint'], True)
    motion = bool(a['joint'].mean() >= .60 and b['mirror'].mean() >= .60 and all(gains))
    return dict(motion=motion, law_specific=right and left, passed=motion and right and left)


def verify(study, stage, result):
    """Raise ValueError on inconsistent aggregate counts, paired tests or decisions."""
    checks = {'070': _digits, '071': _letters, '072': _sand}
    try:
        expected = checks[study](stage, result)
        _check(result['decision'] == (expected if stage == 'full' else None), 'decision')
    except (KeyError, IndexError, TypeError, AttributeError, ArithmeticError) as e:
        raise ValueError('Invalid shared study record') from e
