"""Run python proof_audit_checks.py with SciPy and assertions enabled."""
from collections import Counter
from fractions import Fraction as F
from bqp_experiment_v5 import reference
from joint_compiler_checks import panel
from invariant_spaces import Plan
from invariant_bridge import detect
from proof_audit import audit, check, check_flip, flip, point


def replay():
    counts = Counter()
    for index, (g, o) in enumerate(panel()):
        p = Plan(g, o)
        f = p.forward()
        if 'probability' in f:
            counts['exact forward'] += 1
            continue
        report, proof = audit(p)
        assert check(g, o, proof) == report
        counts['audited'] += 1
        counts['tight'] += report['tight']
        counts[report['verdict']] += 1
        lo, hi = report['outer']
        actual = reference(g, o)[0]
        assert lo <= actual <= hi
        if lo <= F(1,3) and hi >= F(2,3):
            counts['open'] += 1
            counts['symmetric open'] += report['symmetric']
            counts['tight open'] += report['tight']
            counts['open promised' if actual <= F(1,3) or actual >= F(2,3)
                   else 'open gap'] += 1
        if index == 0:
            print('First panel case', report, 'actual', actual)
    print('Panel', dict(counts))
    assert counts['open'] == 505 and counts['audited'] == 677


def symmetry():
    tiny = 0
    for i, (g, o) in enumerate(panel()):
        if i < 650 or i >= 1450:
            continue
        plan = Plan(g, o, width=2, limit=6)
        if len(plan.keys) > 13:
            continue
        assert (flip(plan) is not None) == any(
            check_flip(plan, mask) for mask in range(1 << len(plan.keys)))
        tiny += 1
        if tiny == 100:
            break
    print('Exhaustive parity search cross-checks', tiny)
    plan = Plan([('X',0)], 0)
    assert flip(plan) is None
    for values in ((1, 1, 1), (0, -1, 1), (1, -2, 1), (1,)):
        try:
            point(plan, values)
        except ValueError:
            continue
        raise AssertionError('bad witness accepted')
    assert point(plan, (1, -1, 1)) == -1
    assert not check_flip(plan, 1 << plan.target)
    print('Constant, range, size, equation and symmetry corruptions rejected')


def encode(source, q, m):
    """Attach an identity whose cut hides the source sign."""
    first = max([q]+[i for g in source for i in g[1:]])+1
    a, b = first+m-1, first+2*m-1
    prep = [('H', i) for i in range(a, b+m)]
    fan = [('H', q)]+[('CX', q, j) for j in range(first, a)]
    layer = [('CCX', q, a+j, b+j) for j in range(m)]
    return list(source)+prep+fan+layer+fan[::-1]


def obstruction():
    trials = 0
    for m in range(2, 6):
        gs = encode([], 0, m)
        assert len(gs) == 5*m
        d = detect(gs, 0)
        assert (d['alpha'], d['beta'], d['scalar']) == (F(1, 2**m), 1, False)
        for width in range(1, 3*m+1):
            for full in (False, True):
                # Large plans need only the first forced split or full tree.
                cap = (m+1 if full and width >= m else
                       (m+2 if m <= width < m+2 else
                        (m+7 if m+2 <= width < 3*m else 10000)))
                p = Plan(gs, width=width, full=full, limit=cap)
                if width < m:
                    r, proof = audit(p)
                    assert r['inner'] == (0, 1)
                elif p.stats['partitions'] < 2**(m-1)-1 and p.stats['questions'] < 4**m:
                    assert p.stats['unexpanded']
                    assert p.forward()['interval'] == (0, 1)
                trials += 1
        wide = Plan(gs, width=3*m, limit=None)
        assert wide.stats['questions'] >= 4**m and wide.forward()['probability'] == 0
        print('Encoding m', m, 'wide plan questions', wide.stats['questions'])
    for bit in (0, 1):
        src = [('H', 0), ('H', 1), ('CCX', 0, 1, 2)]+[('X', 2)]*bit
        gs = encode(src, 2, 4)
        true = reference(gs, 2)[0]
        assert true == reference(src, 2)[0]
        t = len(src)+12
        alt = gs[:t]+[('H', 2), ('X', 2), ('H', 2)]+gs[t:]
        assert reference(alt, 2)[0] == 1-true
        r, proof = audit(Plan(gs, 2, limit=None, full=True))
        assert r['inner'][0] <= min(true, 1-true) and r['inner'][1] >= max(true, 1-true)
    print('Width and split configurations', trials, 'plus both source labels with a phase insertion')


if __name__ == '__main__':
    symmetry()
    obstruction()
    replay()
