"""Compare prior-driven errors and benefit on paired, noisy binary tasks."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

import bias_rare
from bias_policy import (READ, KEEP, REVERSE, CHARGE, EXCEPTION_CHARGE, fit, decide,
                         predict, rolling, fit_exception, exception_actions)
from bias_source import DEFAULT, NEAR
from bias_world import TRAIN, TEST, streams
from discovery_equiv import combine, difference
from logic_rules import load
from reuse_world import target, _motif_edges


def bits(row):
    return ''.join(map(str, row))


def dump(archive, record):
    archive.write((json.dumps(record, separators=(',', ':'))+'\n').encode())


def score(truth, prior, readings, actions):
    """Count errors due to adding two votes for memory to three readings."""
    direct = (readings.sum(axis=1) >= 2).astype(np.int8)
    anchor = ((readings.sum(axis=1) + 2*prior) >= 3).astype(np.int8)
    hurt = (anchor != truth) & (direct == truth)
    help_ = (anchor == truth) & (direct != truth)
    correct = predict(actions, prior, readings) == truth
    warn = actions != KEEP
    count = lambda mask: int(mask.sum())
    return dict(n=len(truth), prior=count(prior == truth), direct=count(direct == truth),
                anchor=count(anchor == truth), correct=count(correct),
                hurt=count(hurt), helped=count(help_), warned_hurt=count(warn & hurt),
                warned_help=count(warn & help_), fixed_hurt=count(correct & hurt),
                lost_help=count(~correct & help_), fixed=count((anchor != truth) & correct),
                spoiled=count((anchor == truth) & ~correct),
                added_vs_direct=count(~correct & (direct == truth)),
                saved_vs_direct=count(correct & (direct != truth)))


def trial(w, seed, index):
    x, p, r = w['x'], w['prior'], w['readings']
    train, test = slice(None, TRAIN), slice(TRAIN, None)
    args = (x[train], p[train], r[train])
    frozen = fit(*args)
    a = decide(frozen, x[test])
    b = rolling(x, p, r, TRAIN)
    # Destroy context alignment while preserving calibration columns jointly.
    order = np.random.default_rng([88703, seed, index]).permutation(TRAIN)
    shuffled = fit(x[order], p[train], r[train])
    controls = dict(global_rule=fit(*args, width=0), no_reverse=fit(*args, inverse=False),
                    shuffled=shuffled)
    y, pt, rt = w['truth'][test], p[test], r[test]
    counts = score(y, pt, rt, a)
    for name, m in controls.items():
        counts[name] = int((predict(decide(m, x[test]), pt, rt) == y).sum())
    counts['rolling'] = int((predict(b, pt, rt) == y).sum())
    counts['worlds'] = 1
    counts['width_'+str(len(frozen['keys']))] = 1
    for regime in range(3):
        for action in range(3):
            counts[f'group{regime}_action{action}'] = int(
                ((w['regime'][test] == regime) & (a == action)).sum())
    for i in range(0, TEST, 32):
        s = slice(i, i+32)
        counts[f'rolling_block_{i//32}'] = int((predict(b[s], pt[s], rt[s]) == y[s]).sum())
    rows = [[''.join('ABC'[k] for k in word if k >= 0), bits(ctx), u, bits(sens), v, g, f, h]
            for word, ctx, u, sens, v, g, f, h in zip(w['words'][test].tolist(), x[test].tolist(),
                pt.tolist(), rt.tolist(), y.tolist(), w['regime'][test].tolist(), a.tolist(), b.tolist())]
    return dict(model=frozen, rows=rows, counts=counts)


def contexts(out):
    totals = {}
    records = load(DEFAULT)
    assert len(records) == 100
    with gzip.GzipFile(filename=str(out/'context.jsonl.gz'), mode='wb',
                       mtime=0, compresslevel=3) as archive:
        for j, record in enumerate(records):
            seed, index = 111+j//20, j % 20
            paired = streams(record['rule'], seed, index)
            # Same observations as a real local inversion. Here all readers
            # share a fault and the underlying answer remains the old answer.
            paired['shared'] = dict(paired['local'], truth=paired['stable']['truth'],
                                    regime=paired['stable']['regime'])
            for name, w in paired.items():
                t = trial(w, seed, index)
                totals.setdefault(name, Counter()).update(t['counts'])
                dump(archive, dict(family=name, seed=seed, index=index,
                                   source=[record['seed'], record['index']], **t))
            if index == 19:
                print('context', seed, flush=True)
    return totals


def exact(rule, m, truth):
    """A policy relying on noisy reports is never guaranteed exact."""
    if m['action'] == READ:
        return False
    if m['action'] == REVERSE:
        ending = tuple(reversed(m['ending']))
        correction = dict(next=_motif_edges(ending), out=[0]*len(ending) + [1])
        rule = combine(rule, correction)
    return difference(rule, truth) is None


def rare_trial(record, family):
    w = bias_rare.generate(record, family)
    z, p, r = w['suffixes'], w['prior'], w['readings']
    test = slice(bias_rare.TRAIN, None)
    t = target(family, record['seed'], record['index'])
    before = difference(record['rule'], t) is None
    results = {}
    for budget in (512, bias_rare.TRAIN):
        m = fit_exception(z[:budget], p[:budget], r[:budget])
        a = exception_actions(m, z[test])
        y = w['truth'][test]
        counts = score(y, p[test], r[test], a)
        trigger = w['trigger'][test].astype(bool)
        correct = predict(a, p[test], r[test]) == y
        after = exact(record['rule'], m, t)
        counts.update(worlds=1, changed=int(m['action'] != KEEP), read=int(m['action'] == READ),
                      exact_before=int(before), exact=int(after), lost_exact=int(before and not after),
                      triggered=int(trigger.sum()), trigger_correct=int(correct[trigger].sum()),
                      trigger_prior=int((p[test][trigger] == y[trigger]).sum()),
                      override_rows=int((a != KEEP).sum()))
        results[str(budget)] = dict(model=m, counts=counts)
    return results


def rare(out):
    totals = {}
    with gzip.GzipFile(filename=str(out/'exceptions.jsonl.gz'), mode='wb',
                       mtime=0, compresslevel=3) as archive:
        for family, path in [('pair', DEFAULT), ('near', NEAR)]:
            for record in load(path):
                if record['misses'] > 1:
                    continue
                results = rare_trial(record, family)
                for size, d in results.items():
                    totals.setdefault(family+'_'+size, Counter()).update(d['counts'])
                dump(archive, dict(family=family, seed=record['seed'], index=record['index'],
                                   results=results))
            print('exceptions', family, flush=True)
    return totals


def bench(out):
    out.mkdir(parents=True, exist_ok=True)
    report = dict(settings=dict(seeds=list(range(111, 116)), calibration=TRAIN, test=TEST,
                  table_charge=CHARGE, block=32, window=128, exception_charge=EXCEPTION_CHARGE,
                  budgets=[512, bias_rare.TRAIN], exception_test=bias_rare.TEST),
                  context=contexts(out), exceptions=rare(out))
    (out/'bias.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    for section in ('context', 'exceptions'):
        for name, c in report[section].items():
            print(name, c['n'], c['anchor'], c['correct'], c.get('rolling'), c.get('exact'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    bench(parser.parse_args().out)
