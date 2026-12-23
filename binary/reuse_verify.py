"""Check transfer decisions and outcomes independently of the fitted policy.

Represent each probe as a bit set of candidates. Replay active probes by
bisecting the best error class, then compare rules on all finite sequences.
"""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from reuse_world import SEEDS, target


def output(machine, word):
    q = 0
    for a in word:
        q = machine['next'][q][a]
    return machine['out'][q]


def difference(left, right):
    """The first mismatched reachable pair gives a shortest counterexample."""
    todo = [(0, 0, [])]
    seen = {(0, 0)}
    for i, j, prefix in todo:
        if left['out'][i] != right['out'][j]:
            return prefix
        for action in range(3):
            pair = left['next'][i][action], right['next'][j][action]
            if pair not in seen:
                seen.add(pair)
                todo.append((*pair, prefix+[action]))
    return None


def check_compound(learned, left, right, gate):
    """Verify every reachable output without relying on state numbering."""
    todo = [(0, 0, 0)]
    seen = set(todo)
    for i, j, k in todo:
        x, y = left['out'][i], right['out'][j]
        assert learned['out'][k] == (gate >> (2*x+y)) & 1
        for child in zip(left['next'][i], right['next'][j], learned['next'][k], strict=True):
            if child not in seen:
                seen.add(child)
                todo.append(child)


def probe_pool():
    pool = list(w for n in range(5) for w in product(range(3), repeat=n))
    rng = np.random.default_rng(88604)
    while len(pool) < 512:
        length = int(rng.integers(5, 13))
        word = tuple(rng.integers(3, size=length).tolist())
        if word not in pool:
            pool.append(word)
    return pool


class Audit:
    def __init__(self, bank):
        self.rules = [e['rule'] for e in bank['entries'] if len(e['worlds']) >= 2]
        for i, rule in enumerate(self.rules):
            assert bank['entries'][i]['rule'] == rule
        n = len(self.rules)
        self.pool = probe_pool()
        self.specs = [(0, 0, 0), (0, 0, 15)]
        self.specs.extend((i, i, g) for g in (12, 3) for i in range(n))
        self.single = len(self.specs)
        # Test each truth table for sensitivity to both inputs.
        binary = []
        for g in range(16):
            a, b, c, d = [(g >> k) & 1 for k in range(4)]
            if (a != c or b != d) and (a != b or c != d):
                binary.append(g)
        self.specs.extend((i, j, g) for i, j in combinations(range(n), 2) for g in binary)
        left, right, functions = np.array(self.specs).T
        lut = np.array([[(g >> j) & 1 for j in range(4)] for g in range(16)], np.uint8)
        self.columns = []
        for w in self.pool:
            bits = np.array([output(r, w) for r in self.rules], np.uint8)
            signals = lut[functions, 2*bits[left]+bits[right]]
            packed = np.packbits(signals, bitorder='little')
            self.columns.append(int.from_bytes(packed.tobytes(), 'little'))

    def decision(self, method, record, order):
        n = self.single if method == 'single' else len(self.specs)
        all_bits = (1 << n)-1
        groups = [all_bits]
        remaining = list(order)
        for raw, bit in record['queries']:
            live = next(group for group in groups if group)
            count = live.bit_count()
            k = remaining[0]
            if method != 'random' and count > 1:
                def split(j):
                    votes = (live & self.columns[j]).bit_count()
                    return min(votes, count-votes)
                k = max(remaining, key=split)
            assert self.pool[k] == tuple(raw)
            remaining.remove(k)
            hit = self.columns[k] if bit else ~self.columns[k]
            groups = [(a & hit) | (b & ~hit)
                      for a, b in zip(groups+[0], [0]+groups)]
        low = next(i for i, group in enumerate(groups) if group)
        live = groups[low]
        spec = self.specs[(live & -live).bit_length()-1]
        assert list(spec) == record['spec']
        i, j, gate = spec
        check_compound(record['rule'], self.rules[i], self.rules[j], gate)
        return low, live.bit_count()


def size(machine):
    """Mark pairs that agree for every future continuation."""
    state = [0]
    edges = machine['next']
    for i in state:
        for j in edges[i]:
            if j not in state:
                state.append(j)
    same = {(i, j) for i in state for j in state
            if machine['out'][i] == machine['out'][j]}
    while True:
        viable = {(i, j) for i, j in same if all(p in same for p in zip(edges[i], edges[j]))}
        if viable == same:
            return sum(all((i, j) not in same for j in state if j < i) for i in state)
        same = viable


def schedule(bank):
    """Independent graph checks for task exclusions and previously seen rules."""
    prior = [e['rule'] for e in bank['entries']]
    for a, b in combinations(prior, 2):
        assert difference(a, b) is not None
    prior.extend(dict(next=r['next'], out=[1-v for v in r['out']]) for r in prior[:])
    accepted = []
    for seed in SEEDS:
        count = i = 0
        while count < 20:
            item = target('pair', seed, i)
            if size(item)>1 and all(difference(item, old) is not None for old in prior+accepted):
                yield seed, i, 'pair', item
                yield seed, i, 'near', target('near', seed, i)
                accepted.append(item)
                count += 1
            i += 1
        for i in range(20):
            yield seed, i, 'repeat', target('repeat', seed, i)
            yield seed, i, 'unrelated', target('unrelated', seed, i)
            yield seed, i, 'noise', None


def rng_for(seed, index, word, stream):
    from random import Random
    key = int('1'+''.join(map(str, word)), 3)
    return Random((key << 48) | (seed << 32) | (index << 8) | stream)


def draw_words(rng, used, n, low, high):
    result = []
    while len(result) < n:
        length = int(rng.integers(low, high+1))
        w = tuple(rng.integers(0, 3, size=length).tolist())
        if w not in used:
            result.append(w)
            used.add(w)
    return result


def check_cold(method, samples, candidate):
    """Replay the bounded, library-free learner on the logged observations."""
    from reuse_cold import cold
    budget = int(method[4:])
    calls = iter(samples.items())
    def read(w):
        expected, bit = next(calls)
        assert expected == w
        return bit
    result, count = cold(read, budget)
    assert count == len(samples) <= budget
    assert result == candidate


def check_record(t, audit):
    from functools import lru_cache
    seed, index = t['seed'], t['index']
    truth, methods = t['target'], t['methods']
    assert t['states'] == (size(truth) if truth is not None else None)

    def clean(w):
        if truth is None:
            return rng_for(seed, index, w, 0).randrange(2)
        return output(truth, w)

    @lru_cache(None)
    def observed(w, stream=1):
        rng = rng_for(seed, index, w, stream)
        flips = [int(rng.randrange(10)==0) for _ in range(7)]
        y = clean(w)
        return int(sum(bit ^ y for bit in flips) > 3)

    used = set()
    order = np.random.default_rng([88605, seed, index]).permutation(512).tolist()
    assert set(methods) == {'reuse', 'random', 'single', 'cold24', 'cold512'}
    for method, record in methods.items():
        samples = {tuple(w):bit for w, bit in record['queries']}
        assert len(samples) == len(record['queries'])
        assert all(observed(w) == bit for w, bit in samples.items())
        used.update(samples)
        if method.startswith('cold'):
            check_cold(method, samples, record['rule'])
        else:
            assert len(samples) == 24
            errors, ties = audit.decision(method, record, order)
            assert (errors, ties) == (record['training_errors'], record['ties'])

    rng = np.random.default_rng([88606, seed, index])
    valid = draw_words(rng, used, 24, 16, 22)
    assert t['validation'] == [[list(w), observed(w)] for w in valid]
    for record in methods.values():
        errs = sum(output(record['rule'], w) != observed(w) for w in valid)
        assert record['misses'] == errs and record['accepted'] is (errs <= 1)

    audited = methods['reuse']['accepted']
    log = []
    if audited:
        for suffix in product(range(3), repeat=4):
            w = tuple(rng.integers(3, size=10).tolist()) + suffix
            while w in used:
                w = tuple(rng.integers(3, size=10).tolist()) + suffix
            used.add(w)
            pred = output(methods['reuse']['rule'], w)
            bits = [observed(w)]
            if bits[0] != pred:
                bits += [observed(w, k) for k in (2, 3)]
            log.append([list(w), bits])
            if int(sum(bits) >= 2) != pred and len(bits) > 1:
                audited = False
                break
    assert t['audit'] == log and t['audited'] is audited

    test_rng = np.random.default_rng([88607, seed, index])
    test = draw_words(test_rng, used, 128, 32, 60)
    assert t['test'] == [[list(w), clean(w)] for w in test]
    counts = {}
    for method, record in methods.items():
        rule = record['rule']
        witness = difference(rule, truth) if truth is not None else None
        exact = None if truth is None else witness is None
        assert record['witness'] == witness and record['exact'] is exact
        right = sum(output(rule, w) == y for w, y in t['test'])
        assert record['correct'] == right
        ok = record['accepted']
        counts[method] = dict(n=1, accepted=int(ok), accepted_exact=int(ok and exact is True),
                              exact=int(exact is True), wrong_accept=int(ok and exact is False),
                              tests=128, correct=right, queries=len(record['queries'])+24,
                              accepted_correct=right if ok else 0)
        if method == 'reuse':
            counts[method].update(audited=int(audited), audited_exact=int(audited and exact is True),
                                  audited_wrong=int(audited and exact is False),
                                  extra=sum(len(bits) for _, bits in log))
    assert t['counts'] == counts
    return counts


def verify(out):
    if not __debug__:
        raise ValueError('Run without -O to enable all checks')
    bank = json.loads((Path(__file__).with_name('reuse-results')/'bank.json').read_text())
    audit = Audit(bank)
    trials = schedule(bank)
    totals = defaultdict(lambda: defaultdict(Counter))
    n = 0
    for seed in SEEDS:
        with gzip.open(out/f'traces-{seed}.jsonl.gz', 'rt') as stream:
            for line in stream:
                trial = json.loads(line)
                assert trial['seed'] == seed
                assert (seed, trial['index'], trial['family'], trial['target']) == next(trials)
                counts = check_record(trial, audit)
                for name, row in counts.items():
                    totals[trial['family']][name].update(row)
                n += 1
    assert next(trials, None) is None
    summary = json.loads((out/'reuse.json').read_text())
    assert summary['meta'] == dict(source=bank['n'], distinct=len(bank['entries']),
                                   features=len(audit.rules), candidates=len(audit.specs),
                                   pool=len(audit.pool))
    assert json.loads(json.dumps(totals)) == summary['totals']
    print('Verified', n, 'trials,', 5*n, 'models and', 128*5*n, 'held-out predictions.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('reuse-results'))
    verify(parser.parse_args().out)
