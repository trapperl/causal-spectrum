"""Run python cancellation_budget_checks.py with assertions enabled."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from random import Random

from block_compiler_checks import chain
from bqp_experiment_v5 import reference
from cancellation_budget import cancellation_plan, solve
from joint_compiler_checks import disjoint, panel
from parity_sets import sliced_sum, verifies
from predictive_compiler import _rank
from reuse_compiler import decide


def matrices(n):
    edges = list(combinations(range(n), 2))
    for mask in range(1 << len(edges)):
        rows = [0]*n
        for j, (x, y) in enumerate(edges):
            if mask >> j & 1:
                rows[x] ^= 1 << y
                rows[y] ^= 1 << x
        yield rows


def rank_lemma():
    trials = 0
    for n in range(2, 5):
        choices = list(matrices(n))
        for a in choices:
            for b in choices[1:]:
                c = [x ^ y for x, y in zip(a, b)]
                # Compute the restriction to ker B by explicit enumeration.
                w = [x for x in range(1 << n) if not any((x & row).bit_count() & 1 for row in b)]
                def apply(v):
                    return sum(((v & row).bit_count() & 1) << j for j, row in enumerate(a))
                tail = _rank(sum(((apply(x) & y).bit_count() & 1) << j
                                 for j, y in enumerate(w)) for x in w)
                alpha, beta = _rank(a)-tail, _rank(c)-tail
                assert min(alpha, beta) >= 0 and alpha+beta >= _rank(b)
                assert F(2)**(-alpha//2) + F(2)**(-beta//2) <= 1 + F(2)**(-_rank(b)//2)
                trials += 1
    print('Alternating matrix pairs checked through dimension four', trials)


def direct(n, p):
    return sum((-1)**sum((x & m) == m for m in p) for x in range(1 << n))


def phases():
    rng = Random(602)
    outcomes = Counter()
    for n in range(3, 11):
        for _ in range(50):
            poly = {m for m in range(1 << n) if m.bit_count() <= 3 and not rng.randrange(4)}
            expected = direct(n, poly)
            threshold = rng.choice([F(1), F(3, 4), F(1, 2), F(1, 9), F(1, 36)])
            cert = cancellation_plan(poly, threshold)
            outcomes[cert.terminal] += 1
            assert F(expected, 1 << n)**2 <= cert.bound <= F(3, 4)**len(cert.ranks)
            if cert.forms is None:
                assert cert.bound < threshold
            else:
                assert cert.bound >= threshold
                assert verifies(poly, cert.forms)
                assert sliced_sum((1 << n)-1, poly, cert.forms) == expected
    print('400 random cubic counts and bounds against enumeration', dict(outcomes))
    rng = Random(564)
    p = {sum(1 << i for i in t) for t in combinations(range(14), 3) if rng.randrange(2)}
    cert = cancellation_plan(p, F(1, 9))
    assert cert.terminal == 'high ranks' and F(direct(14, p), 1 << 14)**2 <= cert.bound < F(1, 9)
    print('Dense 14-bit phase, squared bias bound', cert.bound, 'rank tests', cert.tests)
    # The equality boundary must stay eligible for exact evaluation.
    cert = cancellation_plan({7, 56}, F(3, 4))
    assert cert.forms is not None and cert.bound == F(3, 4)
    print('Equality at the threshold retained')


def replay():
    routes, labels = Counter(), Counter()
    calls = tests = stages = peak = 0
    for g, o in panel():
        p = reference(g, o)[0]
        expected = 'YES' if p >= F(2, 3) else 'NO' if p <= F(1, 3) else 'GAP'
        result = solve(g, o, tests=10000, sums=512)
        assert result['label'] == expected
        labels[expected] += 1
        if 'probability' in result:
            assert result['probability'] == p
        else:
            assert expected == 'GAP'
        routes[result.get('reason', 'quadratic evaluation')] += 1
        if 'certificate' not in result:
            continue
        cert = result['certificate']
        tests += cert.tests
        stages += len(cert.ranks)
        assert (1-2*p)**2 <= F(4)**result['d']*cert.bound
        if cert.forms is not None:
            price = 1 << len(cert.forms)
            calls += price
            peak = max(peak, price)
    print('1650 native labels against simulation', dict(labels), dict(routes))
    print('Contraction rank tests', tests, 'kernel restrictions', stages,
          'quadratic sums', calls, 'peak per input', peak)


def scaling():
    assert solve(*disjoint(2), tests=0)['label'] == 'UNRESOLVED'
    assert solve(*disjoint(2), sums=0)['label'] == 'UNRESOLVED'
    for n in (3, 8, 9, 32, 64):
        r = solve(*disjoint(n), sums=512)
        sign = F(3, 4)**n
        assert r['d'] == 0 and r['label'] == ('NO' if sign >= F(1, 3) else 'GAP')
        c = r['certificate']
        assert sign**2 <= c.bound
        if n >= 9:
            assert c.forms is None and len(c.ranks) == 8
        print('Independent tests', n, 'd', r['d'], 'stages', len(c.ranks),
              'squared bias bound', c.bound, 'terminal', c.terminal)
    for n in (4, 8, 16, 32):
        for flip in (False, True):
            gates, output = chain(n, flip=flip)
            r = solve(gates, output, sums=512)
            c = r['certificate']
            assert r['d'] == n and len(c.forms)*2 >= n
            p = (1 - (-1)**flip*(1 + F((1 << (n+1))-1, 1 << (2*n)))/2)/2
            if r['label'] != 'UNRESOLVED':
                assert r['probability'] == p
            else:
                assert r['reason'] == 'quadratic sum cap'
            d = decide(gates, output, probes=0, fallback=False)
            assert d['label'] == ('YES' if flip else 'NO') and d['method'] == 'guard'
            if not flip:
                print('Guarded chain', n, 'd', r['d'], 'parities', len(c.forms),
                      'sums scheduled', 1 << len(c.forms), 'at cap 512', r['label'])
    print('Both guarded labels settled separately by the earlier decision pass')


if __name__ == '__main__':
    rank_lemma()
    phases()
    replay()
    scaling()
