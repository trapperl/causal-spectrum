"""Replay the bias experiment using dense counts and unpruned suffix searches."""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

import bias_rare
from bias_source import DEFAULT, NEAR
from bias_world import streams
from reuse_verify import output
from reuse_world import target


# For each of the 256 contexts, map all 93 possible tables to distinct bins.
KEYS = [k for n in range(4) for k in combinations(range(8), n)]
SIZES = np.array([2**len(k) for k in KEYS])
START = SIZES.cumsum() - SIZES
CONTEXTS = np.array(list(product((0, 1), repeat=8)))
BINS = START + np.column_stack([CONTEXTS[:, k] @ (2**np.arange(len(k))[::-1]) for k in KEYS])


def losses(p, r):
    """One row per example, one column per action, no packed masks."""
    return np.column_stack([(np.roll(r, 1, axis=1) != r).sum(1),
                            (p[:, None] != r).sum(1), (p[:, None] == r).sum(1)])


def tables(bins, costs):
    return np.column_stack([np.bincount(bins.ravel(), np.repeat(c, len(KEYS)),
                                       minlength=SIZES.sum()) for c in costs.T])


def choose(totals, test, global_only=False):
    scores = np.add.reduceat(totals.min(1), START) + (SIZES - 1)*8
    k = 0 if global_only else scores.argmin()
    actions = totals.argmin(1)
    model = dict(keys=list(KEYS[k]), actions=actions[START[k]:START[k]+SIZES[k]].tolist(),
                 score=int(scores[k]))
    return model, actions[test[:, k]]


def metrics(y, p, r, a):
    majority = np.median(r, axis=1)
    # A prior with two votes wins precisely when the sensors are split
    # or unanimously agree with the prior.
    anchor = np.where(r.min(1) == r.max(1), majority, p) == y
    correct = np.column_stack([majority, p, 1-p]) == y[:, None]
    direct = correct[:, 0]
    final = correct[np.arange(len(y)), a]
    hurt, helped = direct & ~anchor, anchor & ~direct
    masks = dict(prior=p == y, direct=direct, anchor=anchor, correct=final,
                 hurt=hurt, helped=helped, warned_hurt=hurt & (a != 1),
                 warned_help=helped & (a != 1), fixed_hurt=hurt & final,
                 lost_help=helped & ~final, fixed=~anchor & final, spoiled=anchor & ~final,
                 added_vs_direct=direct & ~final, saved_vs_direct=~direct & final)
    counts = {key: int(mask.sum()) for key, mask in masks.items()}
    return dict(counts, n=len(y), worlds=1), correct


def check_context(t, w, shuffle):
    x, p, r = w['x'], w['prior'], w['readings']
    bins = BINS[x @ (2**np.arange(8)[::-1])]
    costs = losses(p, r)
    test = bins[512:]
    totals = tables(bins[:512], costs[:512])
    model, a = choose(totals, test)
    assert t['model'] == model
    rolling = [a[:32]]
    for j in range(544, 768, 32):
        recent = tables(bins[j-128:j], costs[j-128:j])
        rolling.append(choose(recent, bins[j:j+32])[1])
    rolling = np.concatenate(rolling)
    s = slice(512, None)
    y, g = w['truth'][s], w['regime'][s]
    counts, correct = metrics(y, p[s], r[s], a)
    controls = dict(global_rule=choose(totals, test, True)[1],
                    no_reverse=choose(totals[:, :2], test)[1],
                    shuffled=choose(tables(bins[shuffle], costs[:512]), test)[1],
                    rolling=rolling)
    for key, act in controls.items():
        counts[key] = int(correct[np.arange(256), act].sum())
    blocks = correct[np.arange(256), rolling].reshape(8, 32).sum(1)
    counts.update({f'rolling_block_{j}': int(n) for j, n in enumerate(blocks)})
    counts[f'width_{len(model["keys"])}'] = 1
    for group, action in product(range(3), repeat=2):
        counts[f'group{group}_action{action}'] = int(((g == group) & (a == action)).sum())
    assert counts == t['counts'], (t['seed'], t['index'], t['family'])
    assert len(t['rows']) == 256
    for i, row in enumerate(t['rows']):
        k = i+512
        assert row[0] == ''.join('ABC'[v] for v in w['words'][k].tolist() if v >= 0)
        assert list(map(int, row[1])) == x[k].tolist() and row[2] == p[k]
        assert list(map(int, row[3])) == r[k].tolist()
        assert row[4:] == [y[i], g[i], a[i], rolling[i]]
    return counts


def contexts(records, pairs):
    totals = defaultdict(Counter)
    for j, record in enumerate(pairs):
        seed, index = 111+j//20, j % 20
        worlds = streams(record['rule'], seed, index)
        worlds['shared'] = dict(worlds['local'], truth=worlds['stable']['truth'],
                                regime=worlds['stable']['regime'])
        shuffle = np.random.default_rng([88703, seed, index]).permutation(512)
        group = {}
        for family, w in worlds.items():
            t = group[family] = next(records)
            assert [t['seed'], t['index'], t['family']] == [seed, index, family]
            assert t['source'] == [record['seed'], record['index']]
            totals[family].update(check_context(t, w, shuffle))
        assert group['shared']['model'] == group['drift']['model'] == group['local']['model']
        for i, row in enumerate(group['local']['rows']):
            shared = group['shared']['rows'][i]
            assert shared[:4] == row[:4] and shared[6:] == row[6:]
            assert group['unseen']['rows'][i][:6] == row[:6]
            assert group['stable']['rows'][i][:6] == group['drift']['rows'][i][:6]
            assert output(record['rule'], ['ABC'.index(c) for c in row[0]]) == row[2]
    assert next(records, None) is None
    return totals


def suffix_search(z, costs):
    """Count every possible ending at every depth, including empty bins."""
    best = dict(action=1, ending=[], gain=0)
    codes = np.zeros(len(z), dtype=int)
    for depth, col in enumerate(z.T, 1):
        codes = 3*codes + col
        sums = np.column_stack([np.bincount(codes, v, minlength=3**depth) for v in costs.T])
        gains = sums[:, 1] - sums.min(1)
        k = gains.argmax()
        if gains[k] > max(12, best['gain']):
            ending = [int(k//3**j % 3) for j in reversed(range(depth))]
            best = dict(action=int(sums[k].argmin()), ending=ending, gain=int(gains[k]))
    return best


def exact(rule, truth, ending=()):
    """Traverse reachable state pairs tracking only a matching suffix prefix."""
    pattern = tuple(reversed(ending))
    prefixes = {pattern[:j] for j in range(len(pattern)+1)}
    todo = [(0, 0, ())]
    seen = set(todo)
    for u, v, tail in todo:
        if (rule['out'][u] ^ truth['out'][v]) != bool(pattern and tail == pattern):
            return False
        for action in range(3):
            match = tail + (action,)
            while match not in prefixes:
                match = match[1:]
            child = rule['next'][u][action], truth['next'][v][action], match
            if child not in seen:
                seen.add(child)
                todo.append(child)
    return True


def exceptions(records, pairs, near):
    totals = defaultdict(Counter)
    twins = {}
    for family, source in [('pair', pairs), ('near', near)]:
        for record in source:
            if record['misses'] > 1:
                continue
            t = next(records)
            seed, index = record['seed'], record['index']
            assert [t['family'], t['seed'], t['index']] == [family, seed, index]
            w = bias_rare.generate(record, family)
            z, p, r = w['suffixes'], w['prior'], w['readings']
            y, trigger = w['truth'][4096:], w['trigger'][4096:].astype(bool)
            if family == 'pair':
                twins[seed, index] = w['truth'], r
            else:
                old_truth, old_readings = twins[seed, index]
                assert np.array_equal(w['truth'] ^ old_truth, w['trigger'])
                assert np.array_equal(r ^ old_readings, np.broadcast_to(w['trigger'][:, None], r.shape))
            truth = target(family, seed, index)
            before = exact(record['rule'], truth)
            assert set(t['results']) == {'512', '4096'}
            for n in (512, 4096):
                m = suffix_search(z[:n], losses(p[:n], r[:n]))
                result = t['results'][str(n)]
                assert m == result['model'], (family, seed, index, n)
                ending = m['ending']
                match = (z[4096:, :len(ending)] == ending).all(1)
                a = np.where(match, m['action'], 1)
                after = m['action'] != 0 and exact(record['rule'], truth, ending)
                counts, correct = metrics(y, p[4096:], r[4096:], a)
                counts.update(changed=int(m['action'] != 1), read=int(m['action'] == 0),
                              exact_before=int(before), exact=int(after),
                              lost_exact=int(before and not after), triggered=int(trigger.sum()),
                              trigger_correct=int(correct[np.where(trigger)[0], a[trigger]].sum()),
                              trigger_prior=int(correct[trigger, 1].sum()),
                              override_rows=int((a != 1).sum()))
                assert counts == result['counts'], (family, seed, index, n)
                totals[f'{family}_{n}'].update(counts)
    assert next(records, None) is None
    return totals


def verify(out):
    if not __debug__:
        raise RuntimeError('Run without -O so all verification assertions are enabled')
    report = json.loads((out/'bias.json').read_text())
    assert report['settings'] == dict(seeds=list(range(111, 116)), calibration=512, test=256,
        table_charge=8, block=32, window=128, exception_charge=12, budgets=[512, 4096],
        exception_test=2048)
    pairs, near = [json.loads(path.read_text()) for path in (DEFAULT, NEAR)]
    assert len(pairs) == len(near) == 100
    assert [sum(m['misses'] <= 1 for m in source) for source in (pairs, near)] == [98, 87]
    assert [(m['seed'], m['index']) for m in pairs] == [(m['seed'], m['index']) for m in near]
    with gzip.open(out/'context.jsonl.gz') as f:
        assert contexts(map(json.loads, f), pairs) == report['context']
    print('Verified 800 context worlds and all predictions, controls and totals.', flush=True)
    with gzip.open(out/'exceptions.jsonl.gz') as f:
        assert exceptions(map(json.loads, f), pairs, near) == report['exceptions']
    print('Verified both budgets for every accepted proposal and all exception totals.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    verify(parser.parse_args().out)
