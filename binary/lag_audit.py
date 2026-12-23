"""073–075. Reconstruct decisions from counts, masks and paired per-unit scores."""
from base64 import b64decode
from math import sqrt

import numpy as np

import lag_digits
import lag_sand
import lag_text
from shared_audit import _check, _close, _counts, _pair


def _digits(stage, r):
    train, n = lag_digits.SIZES[stage]
    full = stage == 'full'
    methods = r['methods']
    _check((r['train'], r['test']) == (train, n) and
           r['dataset'] == ('MNIST' if full else 'synthetic IDX fixture') and
           methods.keys() == {'learned', 'random', 'hand'}, 'digit split')
    _check(not full or methods['hand']['prediction_sha256'] == lag_digits.HAND_DIGEST,
           '070 reference')
    errors = {}
    for name, row in methods.items():
        raw = b64decode(row['error_bits_le_base64'], validate=True)
        bits = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder='little')
        errors[name] = bits[:n].astype(bool)
        _check(len(bits) == (n+7)//8 * 8 and not bits[n:].any()
               and row['correct'] == n-int(bits.sum()) and 0 <= row['shifted_correct'] <= n,
               'digit error mask')
        _close(row['accuracy'], row['correct']/n)
        _close(row['shifted_accuracy'], row['shifted_correct']/n)
        prev_kept = prev_hits = 0
        for percent in (90, 99, 100):
            c = row['coverage'][str(percent)]
            kept, hits = c['kept'], c['correct']
            _check(kept == n*percent//100 and 0 <= hits-prev_hits <= kept-prev_kept
                   and (percent < 100 or hits == row['correct']), 'coverage counts')
            _close(c['risk'], (kept-hits)/kept)
            prev_kept, prev_hits = kept, hits

    flags = r['high_margin_disagreements']
    _check(len({f['index'] for f in flags}) == len(flags) == min(20, int(errors['learned'].sum()))
           and flags == sorted(flags, key=lambda f: (-f['margin'], f['index'])), 'review order')
    for f in flags:
        i = f['index']
        _check(0 <= i < n and errors['learned'][i] and f['margin'] >= 0
               and f['predicted'] != f['official']
               and (f['official'] != f['hand']) == errors['hand'][i], 'flagged example')

    for pairs, field in [(r['paired_vs_learned'], 'correct'), (r['shifted_pairs'], 'shifted_correct')]:
        _check(pairs.keys() == {'random', 'hand'}, 'digit controls')
        for name, pair in pairs.items():
            a, b = _counts([pair['learned_only'], pair['control_only']], (2,), n).tolist()
            joint = methods['learned'][field]
            _check(0 <= joint-a == methods[name][field]-b and joint+b <= n, 'discordances')
            if field == 'correct':
                _check(a == (errors[name] & ~errors['learned']).sum()
                       and b == (errors['learned'] & ~errors[name]).sum(), 'paired masks')
            _close(pair['gain'], (a-b)/n)
            _close(pair['se'], sqrt((n*(a+b)-(a-b)**2)/(n*n*(n-1))))
    control, hand = (r['paired_vs_learned'][k] for k in ('random', 'hand'))
    gates = dict(at_least_90=methods['learned']['accuracy'] >= .90,
                 beats_random=control['gain'] > 2*control['se'],
                 near_hand=hand['gain']-2*hand['se'] > -.03)
    return dict(**gates, passed=all(gates.values()))


def _text(stage, r):
    names, n, novel = r['test_files'], r['test'], r['novel_count']
    controls = {'hand', 'random', 'trigram'}
    _check(r['teacher_forcing'] is True and r['width'] == lag_text.WIDTH
           and 0 <= novel <= n and r['train'] > 0
           and all(r[k] == v for k, v in lag_text._split(stage)[1].items()), 'text split')
    _check(r['methods'].keys() == controls | {'learned'} and r['paired'].keys() == controls
           and r['family_sensitivity'].keys() == (controls if stage == 'full' else set()),
           'text controls')
    same = r['lags']['learned'] == r['lags']['hand']
    _check(r['same_as_hand'] == same and (not same or r['methods']['learned'] == r['methods']['hand']),
           'identical text offsets')
    losses = {}
    sizes = [r['methods']['learned']['documents'][key]['n'] for key in names]
    for key, row in r['methods'].items():
        docs = [row['documents'][f] for f in names]
        pooled = row['pooled']
        _check(row['documents'].keys() == set(names) and sizes == [d['n'] for d in docs]
               and sum(sizes) == pooled['n'] == n
               and sum(d['correct'] for d in docs) == pooled['correct']
               and (row['novel']['n'] == novel if novel else row['novel'] is None), 'text counts')
        for d in docs+[pooled]+([row['novel']] if novel else []):
            _check(0 <= d['correct'] <= d['n'] and 0 <= d['bits_per_byte'] < 64, 'byte score')
            _close(d['accuracy'], d['correct']/d['n'])
        losses[key] = np.array([d['bits_per_byte'] for d in docs])
        _close(pooled['bits_per_byte'], np.average(losses[key], weights=sizes))
    wins = {}
    for key in controls:
        delta = losses[key]-losses['learned']
        supported = _pair(r['paired'][key], delta)
        if key != 'hand':
            wins[key] = supported
        if stage == 'full':
            _pair(r['family_sensitivity'][key], delta.reshape(-1, 2).mean(1))
    hand = r['paired']['hand']
    close = hand['gain']-2*hand['se'] > -lag_text.MARGIN
    return dict(beats_controls=wins, close_to_hand=close, passed=close and all(wins.values()))


def _sand(stage, r):
    train, count, steps, side = lag_sand.SIZES[stage]
    limit = 2*steps*side**2
    _check((r['train_boards'], r['test_boards'], r['steps'], r['side']) == lag_sand.SIZES[stage]
           and r['test'] == count*limit and r['train'] == 2*train*side**2, 'sand split')
    action, offsets = lag_sand.N, r['offsets']
    expected = lag_sand.hand(side)
    _check(len(set(offsets)) == len(offsets) == 10 and min(offsets) >= 0 and max(offsets) <= action
           and r['action_selected'] == (action in offsets) and r['hand_offsets'] == list(expected)
           and r['spatial_hits'] == len((set(offsets) & set(expected))-{action}), 'sand offsets')
    scores, methods = {}, r['methods']
    controls = {'hand', 'blind', 'random', 'copy'}
    _check(methods.keys() == controls | {'learned'} and r['paired_vs_learned'].keys() == controls,
           'sand controls')
    for name, m in methods.items():
        b = m['by_board']
        hit, union, pairs, good, both = [_counts(b[k], (count,), limit) for k in
            ('intersection', 'union', 'divergent_pairs', 'hits', 'both_correct')]
        _check((union > 0).all() and (hit <= union).all() and (pairs > 0).all()
               and (2*pairs <= limit).all() and (2*both <= good).all() and (good <= pairs+both).all()
               and b['divergent_pairs'] == methods['learned']['by_board']['divergent_pairs'],
               'sand counts')
        _check(m['exact_pairs'] == int((hit == union).sum())
               and 2*m['exact_pairs'] <= m['exact_paths'] <= count+m['exact_pairs'], 'exact paths')
        if name in ('blind', 'copy'):
            _check(not both.any(), 'action-independent predictions')
        _close(m['pixel_accuracy'], 1-(union-hit).sum()/r['test'])
        scores[name] = dict(change_iou=hit/union, divergent_accuracy=good/(2*pairs))
        for field, values in scores[name].items():
            _close(m[field], values.mean())
    wins = {}
    for name in controls:
        wins[name] = {field: _pair(r['paired_vs_learned'][name][field],
                                   values-scores[name][field], sand=True)
                      for field, values in scores['learned'].items()}
    motion = (methods['learned']['change_iou'] >= .60 and wins['random']['change_iou']
              and wins['copy']['change_iou'])
    uses = (action in offsets and methods['learned']['divergent_accuracy'] >= .75
            and wins['blind']['divergent_accuracy'])
    return dict(motion=motion, action=uses, passed=motion and uses)


def verify(study, stage, r):
    """Check aggregates without replaying test data. Development runs have no decision."""
    try:
        expected = {'073': _digits, '074': _text, '075': _sand}[study](stage, r)
        _check(r['decision'] == (expected if stage == 'full' else None), 'decision')
    except (KeyError, IndexError, AttributeError, ArithmeticError, TypeError) as e:
        raise ValueError('Invalid lag study record') from e
