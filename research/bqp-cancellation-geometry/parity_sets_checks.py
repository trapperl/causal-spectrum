"""Independent exhaustive checks, earlier native replay and a growing family."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from random import Random

from bqp_experiment_v5 import reference
from joint_compiler import combine, compile_plan
from joint_compiler_checks import panel
from parity_sets import find_parities, sliced_sum, solve
from predictive_compiler import forecast
from projection_influence_checks import direct_sign


def spaces(n, dim):
    """Enumerate subspaces once each by reduced row echelon bases."""
    for pivots in combinations(range(n), dim):
        positions = [(i, 1 << j) for i, a in enumerate(pivots)
                     for j in range(a+1, n) if j not in pivots]
        for mask in range(1 << len(positions)):
            rows = [1 << j for j in pivots]
            for k, (i, b) in enumerate(positions):
                if (mask >> k) & 1:
                    rows[i] |= b
            yield rows


def brute_minimum(n, table):
    # Independent third differences of the truth table on a candidate kernel.
    def flat(rows):
        for a, b, c in combinations(rows, 3):
            if (table[0] ^ table[a] ^ table[b] ^ table[c] ^ table[a ^ b]
                    ^ table[a ^ c] ^ table[b ^ c] ^ table[a ^ b ^ c]):
                return False
        return True
    for d in range(n+1):
        if any(flat(rows) for rows in spaces(n, n-d)):
            return d


def exhaustive():
    rng = Random(636)
    counts, routes = Counter(), Counter()
    for n, size in ((5, 1024), (6, 80), (7, 40), (8, 12)):
        triples = [m for m in range(1 << n) if m.bit_count() == 3]
        for j in range(size):
            mask = j if n == 5 else rng.getrandbits(len(triples))
            p = {m for i, m in enumerate(triples) if (mask >> i) & 1}
            p.update(m for m in range(1 << n) if m.bit_count() < 3 and rng.randrange(2))
            table = [sum((m & x) == m for m in p) % 2 for x in range(1 << n)]
            best = brute_minimum(n, table)
            result = find_parities(p, best, probes=None)
            assert result.status == 'minimum' and len(result.forms) == best
            assert sliced_sum((1 << n)-1, p, result.forms) == len(table)-2*sum(table)
            if best:
                assert find_parities(p, best-1, probes=None).status == 'absent'
            counts[best] += 1
            routes.update(result.stats)
    assert routes['general searches'] > 0
    print('Independent truth tables and minimum dimensions', sum(counts.values()), dict(counts))
    print('Complete recursive searches entered', routes['general searches'])
    assert find_parities({7, 56}, 2, probes=1).status == 'unknown'
    try:
        sliced_sum(63, {7, 56}, (1,))
    except ValueError:
        pass
    else:
        raise AssertionError('invalid single parity accepted')


def mixed(d, repeat, flip=False):
    """Use all nonzero combinations of z_0 XOR z_j and a reversible y change."""
    n = (2**d-1)*repeat
    z = d+1
    guard = z+n
    flag, aux, out = guard+1, guard+2, guard+3
    gates = [('H', i) for i in range(guard+1)]
    for i in range(n):
        a = 1+i//repeat
        controls = [j+1 for j in range(d) if (a >> j) & 1]+[0]*(a.bit_count() % 2)
        block = [('CCX', j, y, flag) for j in controls for y in range(z+i, min(guard, z+i+2))]
        block.append(('CCX', guard, flag, aux))
        gates += block+[('H', out+i+1), ('CCX', out+i+1, aux, out)]+block[::-1]
    return gates+[('X', out)]*flip, out


def family():
    for d in range(1, 7):
        r = (d+1)//(1 << (d-1))+1
        n = r*((1 << d)-1)
        active = r*(1 << (d-1))
        fraction = (1+((1 << d)-1)*F(1, 1 << active))/(1 << d)
        for flip in (False, True):
            g, o = mixed(d, r, flip)
            exact = (-1)**flip*(1+fraction)/2
            result = solve(g, o, depth=d+1, budget=1 << (d+1))
            search = result['search']
            assert result['method'] == 'parity set'
            assert search.status == 'minimum' and len(search.forms) == d+1
            assert not search.stats.get('general searches')
            assert 1-2*result['probability'] == exact
            assert result['label'] == ('YES' if flip else 'NO')
            if d <= 2:
                assert reference(g, o, max_states=1 << 20)[0] == result['probability']
                assert direct_sign(g, o) == exact
            if not flip:
                p = forecast(g, o)
                assert len(p.checks) == 2*n
                earlier = compile_plan(p)
                assert earlier.sign() == exact
                print('Mixed', d, 'gates', len(g), 'checks', len(p.checks),
                      'minimum', len(search.forms), 'rank tests', search.stats['rank tests'],
                      'fixed cases', search.cases, 'adaptive sums', earlier.evaluations)


def replay():
    counts, total = Counter(), 0
    coverage = Counter()
    for i, (g, o) in enumerate(panel()):
        p = forecast(g, o)
        a = solve(g, o, depth=4, probes=100000)
        report = a['search']
        assert a['probability'] == reference(g, o)[0]
        if report is None:
            assert p.impossible
            coverage['zero by inconsistent checks'] += 1
        else:
            coverage[report.status] += 1
            assert report.status != 'unknown'
        if p.evaluations <= 256:
            continue
        counts[report.cases] += 1
        total += report.stats['probes']
        if report.forms is not None:
            assert a['method'] == 'parity set'
        else:
            assert a['method'] == 'joint'
        print('Case', i, report.status, 'fixed cases', report.cases,
              'probes', report.stats['probes'], a['method'])
    assert sum(coverage.values()) == 1650 and sum(counts.values()) == 28
    print('1650 exact against native simulation, through four parities', dict(coverage))
    print('28 earlier inputs, fixed cases (None means absent through four)',
          dict(counts), 'probes', total)


if __name__ == '__main__':
    exhaustive()
    family()
    replay()
