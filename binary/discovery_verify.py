"""Replay the discovery traces using the physical simulator and saved bit counts.

The verifier reads the scored machine only after evaluating the learned
predictions. It checks finite behavior by traversing the combined graph
of the two physical starting states, the hidden mechanism and the proposal.
"""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from evidence_world import table
from probe_world import physical_moves
from recovery_verify import key
from sense_world import SEEDS


SHORT = tuple(w for n in range(6) for w in product(range(3), repeat=n))
EMPTY = {'next': [[0, 0, 0]], 'out': [0]}


class Physics:
    """Track physical states u and v as the single index 8*u + v."""
    def __init__(self, seed):
        self.codes = key(seed)[1].tolist()
        self.moves = [[8*op[u]+op[v] for u in range(8) for v in range(8)]
                      for op in physical_moves(seed).tolist()]
        self.readings = [[(f[u], 1-f[v], f[7-v]) for u in range(8) for v in range(8)]
                         for f in table(seed).T.tolist()]

    def setup(self, record):
        start = self.codes.index(record['start'])
        self.start = 8*start + (7-start)
        self.available = [self.moves[j] for j in record['menu']]
        self.bits = self.readings[record['gate']]

    def old(self, word):
        state = self.start
        for a in word:
            state = self.available[a][state]
        return self.bits[state]

    def exact(self, cause, hidden, deployed, correction):
        """Compare all four predictors against the hidden behavior in one pass."""
        match = [True]*4
        root = self.start, 0, 0
        todo = [(root, ())]
        reached = {root}
        witness = None
        for (state, h, c), word in todo:
            old = self.bits[state]
            truth = old[cause] ^ hidden['out'][h]
            selected = old[deployed] ^ correction['out'][c]
            if selected != truth and witness is None:
                witness = list(word)
            for i, bit in enumerate((*old, selected)):
                match[i] &= (bit == truth)
            for a, edge in enumerate(self.available):
                node = edge[state], hidden['next'][h][a], correction['next'][c][a]
                if node not in reached:
                    reached.add(node)
                    todo.append((node, word+(a,)))
        return match[3], not any(match[:3]), witness


def minimum_states(hidden):
    """Mark distinguishable pairs backwards from unequal current readings."""
    out, edges = hidden['out'], hidden['next']
    states = [0]
    for u in states:
        for child in edges[u]:
            if child not in states:
                states.append(child)
    same = {(u, v) for u in states for v in states if out[u] == out[v]}
    while True:
        keep = {(u, v) for u, v in same if all(pair in same for pair in zip(edges[u], edges[v]))}
        if keep == same:
            return sum(all((u, v) not in same for v in states if v < u) for u in states)
        same = keep


def output(machine, word):
    state = 0
    for a in word:
        state = machine['next'][state][a]
    return machine['out'][state]


def majority(pairs, repeats, low, high):
    votes = {}
    for raw, ones in pairs:
        w = tuple(raw)
        assert low <= len(w) <= high and set(w) <= {0, 1, 2}
        assert 0 <= ones <= repeats and w not in votes
        votes[w] = int(ones > repeats//2)
    return votes


def verify_rule(rig, model, train):
    """Read the winning state table directly from its recorded observations."""
    rule = model['rule']
    if rule == EMPTY:
        return
    starts, tests = (list(map(tuple, model[k])) for k in ('access', 'tests'))
    assert starts[0] == tests[0] == ()
    def signature(prefix):
        return tuple(train[prefix+t] ^ rig.old(prefix+t)[model['base']] for t in tests)
    rows = list(map(signature, starts))
    assert len(set(rows)) == len(rows) <= 8
    assert [row[0] for row in rows] == rule['out']
    for i, prefix in enumerate(starts):
        assert [rows.index(signature(prefix+(a,))) for a in range(3)] == rule['next'][i]


def verify_one(rig, record):
    rig.setup(record)
    model = record['model']
    train = majority(record['queries'], 11, 0, 12)
    valid = majority(record['validation'], 5, 13, 16)
    assert model['queries'] == len(train)
    assert len(valid) == 96 and len(record['test']) == 128
    verify_rule(rig, model, train)
    old = {w: rig.old(w) for w in SHORT}
    fit = [sum(old[w][h] != train[w] for w in SHORT) for h in range(3)]
    assert fit == model['fit_misses']
    errors = [0]*4
    rule, base = model['rule'], model['base']
    for w, y in valid.items():
        predictions = rig.old(w)
        candidate = predictions[base] ^ output(rule, w)
        for j, v in enumerate((*predictions, candidate)):
            errors[j] += int(v != y)
    assert errors[:3] == model['old_misses'] and errors[3] == model['validation_misses']
    best = min(range(3), key=lambda j: (errors[j], fit[j], j))
    assert best == model['best_old']
    if rule == EMPTY:
        assert base == errors.index(min(errors[:3]))
    else:
        assert errors[3]+2*len(rule['out']) < min(errors[:3])
    status = 'open' if errors[3] > 8 else ('old' if rule == EMPTY else 'new')
    assert status == model['status']
    if status == 'open':
        base, rule = best, EMPTY

    # Compare the response to other words with the same signature, or with
    # the same final pair of actions, using discovery observations only.
    signatures, endings = Counter(), Counter()
    for w in SHORT:
        signatures[old[w]] += 1 if train[w] else -1
        endings[w[-2:]] += 1 if train[w] != old[w][best] else -1
    successes = [0]*4
    hidden = record['box']
    for w, y, saved in record['test']:
        assert 23 <= len(w) <= 42 and y in (0, 1) and set(w) <= {0, 1, 2}
        p = rig.old(w)
        signature = int(signatures[p] > 0) if signatures[p] else p[best]
        short = p[best] ^ int(endings[tuple(w[-2:])] > 0)
        forecast = p[base] ^ output(rule, w)
        assert [p[best], signature, short, forecast] == saved
        if hidden is not None:
            assert y == (p[record['base']] ^ output(hidden, w))
        for j, prediction in enumerate(saved):
            successes[j] += int(prediction == y)
    if hidden is None:
        assert record['family'] == 'random_bits'
        exact = novel = witness = minimum = None
    else:
        exact, novel, witness = rig.exact(record['base'], hidden, base, rule)
        minimum = minimum_states(hidden)
    assert record['exact'] is exact and record['novel'] is novel
    assert record['witness'] == witness and record['minimum'] == minimum
    totals = dict(n=1, tests=len(record['test']), queries=len(train),
                  exact=int(exact is True), novel=int(novel is True),
                  new_exact=int(status == 'new' and exact is True and novel is True),
                  min_size_recovered=int(status == 'new' and len(rule['out']) == minimum),
                  new_on_known=int(novel is False and status == 'new'),
                  all_tests_but_inexact=int(successes[3] == 128 and exact is False),
                  new=int(status == 'new'), old=int(status == 'old'), open=int(status == 'open'))
    for j, name in enumerate(('old', 'signature', 'short', 'chosen')):
        totals[name+'_correct'] = successes[j]
    for k, value in totals.items():
        assert value == record['metrics'][k], (record['family'], record['index'], k)


def draws(key, seed, index, count, low, high):
    """Recreate word draws from the independent RNG stream for each stage."""
    rng = np.random.default_rng([key, seed, index])
    lengths = rng.integers(low, high+1, count)
    source = rng.integers(3, size=(count, high)).tolist()
    return [tuple(row[:length]) for row, length in zip(source, lengths)]


def followup(rig, original, record):
    """Check the original fallback, all new noise draws and the revisited rule."""
    rig.setup(original)
    seed, index, family = (record[k] for k in ('seed', 'index', 'family'))
    model = original['model']
    prior, cause = record['prior'], record['base']
    assert cause == original['base'] and prior == model['best_old']
    if model['status'] != 'open':
        assert rig.exact(model['base'], model['rule'], prior, EMPTY)[0]
    hidden = record['box']
    if family == 'varied':
        delay = int(np.random.default_rng([88532, seed, index]).integers(18, 30))
        assert hidden['out'] == [0]*delay + [1]
        assert hidden['next'] == [[j]*3 for j in range(1, delay+1)] + [[delay]*3]
    else:
        assert hidden == original['box']

    votes = majority(record['log'], 21, 0, 90)
    tests = record['test']
    # Exclude every seen word, including actual validation calls, before
    # comparing the frozen and revised rules on exactly the same inputs.
    fresh = [w for w in draws(88537, seed, index, 128, 1, 90)
             if w not in votes and bytes(w) not in original['seen']]
    assert list(dict.fromkeys(fresh)) == [tuple(t[0]) for t in tests]
    words = list(votes) + [tuple(t[0]) for t in tests]
    old = [rig.old(w) for w in words]
    if hidden is None:
        assert family == 'random_bits'
        clean = np.random.default_rng([88533, seed, index]).integers(2, size=len(words)).tolist()
    else:
        clean = [p[cause] ^ output(hidden, w) for w, p in zip(words, old)]
    noise = np.random.default_rng([88534, seed, index]).integers(100, size=(len(votes), 21))
    errors = (noise < 10).sum(axis=1)
    counts = np.where(clean[:len(votes)], 21-errors, errors)
    np.testing.assert_array_equal(counts, [ones for _, ones in record['log']])

    rule = record['rule']
    status = 'open' if rule is None else ('kept' if rule == EMPTY else 'revised')
    assert record['status'] == status
    if status != 'open':
        probes = draws(88535, seed, index, 12, 20, 47)
        assert all((votes[w] ^ rig.old(w)[prior]) == output(rule, w) for w in probes)
    if status == 'revised':
        validation = draws(88536, seed, index, 48, 32, 52)
        assert sum((votes[w] ^ rig.old(w)[prior]) != output(rule, w) for w in validation) <= 3
    rule = rule or EMPTY
    before = after = 0
    for i, (w, y, a, b) in enumerate(tests, start=len(votes)):
        assert y == clean[i] and a == old[i][prior] and b == (a ^ output(rule, w))
        before += int(y == a)
        after += int(y == b)
    exact = None if hidden is None else rig.exact(cause, hidden, prior, rule)[0]
    assert record['exact'] is exact
    result = dict(n=1, exact=int(exact is True), queries=len(votes), states=len(rule['out']),
                  tests=len(tests), before=before, after=after, open=int(status == 'open'),
                  kept=int(status == 'kept'), revised=int(status == 'revised'))
    assert result == record['metrics']
    return result


def verify_revision(out, contexts):
    summary = json.loads((out/'revision.json').read_text())
    rigs = {seed: Physics(seed) for seed in SEEDS}
    totals = defaultdict(Counter)
    with gzip.open(out/'revision.jsonl.gz', 'rt') as stream:
        for line in stream:
            trace = json.loads(line)
            seed, index, family = (trace[k] for k in ('seed', 'index', 'family'))
            prior = contexts.pop((seed, index, family))
            totals[family].update(followup(rigs[seed], prior, trace))
    assert not contexts
    assert {k: dict(v) for k, v in totals.items()} == summary
    print('Verified', sum(t['n'] for t in totals.values()), 'follow-ups and',
          sum(t['tests'] for t in totals.values()), 'fresh before/after pairs.')


def verify(out):
    if not __debug__:
        raise ValueError('Run without -O to enable verification')
    summary = json.loads((out/'discovery.json').read_text())
    totals = defaultdict(Counter)
    identities = set()
    revisit = (out/'revision.json').is_file() and (out/'revision.jsonl.gz').is_file()
    contexts = {}
    for seed in SEEDS:
        rig = Physics(seed)
        by_seed = defaultdict(Counter)
        with gzip.open(out/f'traces-{seed}.jsonl.gz', 'rt') as stream:
            for line in stream:
                record = json.loads(line)
                assert record['seed'] == seed
                identity = (seed, record['family'], record['index'])
                assert identity not in identities
                identities.add(identity)
                verify_one(rig, record)
                totals[record['family']].update(record['metrics'])
                by_seed[record['family']].update(record['metrics'])
                if revisit and record['family'] in ('delayed', 'known', 'random_bits'):
                    source = {k: record[k] for k in ('model', 'start', 'menu', 'gate', 'base', 'box')}
                    source['seen'] = {bytes(row[0]) for k in ('queries', 'validation', 'test')
                                      for row in record[k]}
                    contexts[(seed, record['index'], record['family'])] = source
                    if record['family'] == 'delayed':
                        contexts[(seed, record['index'], 'varied')] = source
        assert {k: dict(v) for k, v in by_seed.items()} == summary['worlds'][str(seed)]
    assert {k: dict(v) for k, v in totals.items()} == summary['totals']
    print('Verified', len(identities), 'machines and',
          sum(t['tests'] for t in totals.values()), 'held-out predictions per method.')
    if revisit:
        verify_revision(out, contexts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('discovery-results'))
    verify(parser.parse_args().out)
