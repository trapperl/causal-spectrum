"""Run from the research directory with assertions enabled."""
from fractions import Fraction as F
from functools import cache
from bqp_experiment_v5 import bitlist, decision_polynomial, reference
from global_measurement import _fold, solve
from promise_width import evaluate, affine_sum


@cache
def basis(n):
    """Products of basis elements. Each extension satisfies t*t = t+c."""
    if n == 1:
        return ((1,),)
    assert n > 1 and n % 2 == 0
    m = n//2
    old = basis(m)

    def entry(j,k):
        p = old[j%m][k%m]
        if j < m and k < m:
            return p
        high = p << m
        if j >= m and k >= m:
            for b in bitlist(p):
                high ^= old[m-1][b.bit_length()-1]
        return high

    return tuple(tuple(entry(j,k) for k in range(n)) for j in range(n))


def instance(n, flip):
    coeff = [[] for _ in range(n)]
    for j,row in enumerate(basis(n)):
        for k,word in enumerate(row):
            assert word
            for b in bitlist(word):
                coeff[b.bit_length()-1].append((j,n+k))
    guard, out = 2*n, 3*n+1
    gates = [('H',q) for q in range(guard+1)]
    for i,pairs in enumerate(coeff):
        gates.extend(('CCX',j,k,guard+1+i) for j,k in pairs)
    gates.extend(('CCX',guard+1+i,guard,out) for i in range(n))
    return gates + [('X',out)]*flip, out, coeff


def predicted(n, flip, coeff):
    g = 1 << (2*n)
    a = 1 << (4*n+1)
    z, b = a << 1, a << 2
    p = {z, z|a, z|b}
    if flip:
        p.update([a,b])
    for i,pairs in enumerate(coeff):
        u = g << (1+2*i)
        r = u << 1
        v = b << (n-i)
        p.update([u|r,v|r,g|a|r,g|b|r])
        for j,k in pairs:
            bits = (1 << j) | (1 << k)
            p.update([u|bits,v|bits])
    return p, (1 << (5*n+4))-1, 8*n+6


def family(n, flip):
    gates, out, coeff = instance(n,flip)
    p,l,h = decision_polynomial(gates,out)
    assert (p,l,h) == predicted(n,flip,coeff)
    assert _fold(p,l,{}) == (p,l,0)
    expected = F((1 << n)-1, 4 << n)
    if flip:
        expected = 1-expected
    if n == 4:
        assert reference(gates,out)[0] == expected
    old = solve(gates,out)
    assert old.get('method') != 'commuting'
    assert old.get('probability',expected) == expected
    if n >= 16:
        assert old.get('reason') == 'contraction limit'
    result,stats = evaluate(gates,out)
    assert result == expected and stats['ranks'] == [0,2*n], (result,stats)
    print(n, flip, out+1, len(gates), len(p), 2*n-1, old['label'],
          stats['remaining'], stats['ranks'], result, flush=True)


def assignments(mask):
    a = [0]
    for b in bitlist(mask):
        a.extend([x | b for x in a])
    return a


def truth(poly, live):
    return tuple(sum((m & x) == m for m in poly) % 2 for x in assignments(live))


@cache
def canonical(values):
    """Brute-force all affine bijections on at most three surviving bits."""
    assert len(values) <= 8

    def images(span):
        if len(span) == len(values):
            for c in range(len(values)):
                yield tuple(values[x ^ c] for x in span)
        else:
            for b in range(1,len(values)):
                if b not in span:
                    yield from images(span + [x ^ b for x in span])

    return min(images([0]))


@cache
def check_orders(poly, live):
    from promise_width import reduce_direction
    values = truth(poly,live)
    direct = sum((-1)**v for v in values)
    outputs = set()
    for i,v in enumerate(assignments(live)):
        if not v:
            continue
        diff = [a ^ values[j ^ i] for j,a in enumerate(values)]
        if any(diff[j] != (diff[0] ^ (sum(diff[b] ^ diff[0] for b in bitlist(j)) % 2))
               for j in range(len(diff))):
            continue
        p,l,k = reduce_direction(poly,live,v)
        assert k * sum((-1)**z for z in truth(p,l)) == direct
        factor, form = check_orders(p,l) if k else (0, ())
        outputs.add((factor*k,form))
    if not outputs:
        return 1,canonical(values)
    assert len(outputs) == 1
    return outputs.pop()


def exhaustive():
    for mask in range(1 << 15):
        # 0,...,14 index all square-free monomials except x0*x1*x2*x3.
        poly = frozenset(m for m in range(15) if mask >> m & 1)
        factor,form = check_orders(poly,15)
        p,l,k = affine_sum(poly,15)
        assert (k,canonical(truth(p,l)) if k else ()) == (factor,form)
    check_orders.cache_clear()
    print('All 32768 four-bit ANFs of degree <=3, every affine summation order passed',
          flush=True)


def random_checks():
    from random import Random
    from bqp_experiment_v5 import substitute
    from joint_compiler import shared_parity
    from promise_width import quadratic_sum
    rng = Random(920041)
    for i in range(1000):
        n = rng.randint(3,8)
        gates = []
        for _ in range(rng.randrange(50)):
            op = rng.choice(('H','H','CCX','CCX','X','CX'))
            gates.append((op,*rng.sample(range(n), dict(H=1,CCX=3,X=1,CX=2)[op])))
        o = rng.randrange(n)
        value,stats = evaluate(gates,o,tables=True)
        assert value == reference(gates,o)[0], (i,stats)
    for i in range(50):
        gates,o,_ = instance(4,i%2)
        p,l,h = decision_polynomial(gates,o)
        for _ in range(120):
            a,b = rng.sample(tuple(bitlist(l)),2)
            p = substitute(p,a,{a,b,0} if rng.randrange(2) else {a,b})
        p,l,k = affine_sum(p,l)
        assert l.bit_count() == 9 and k == 1 << 10
        parity = shared_parity([m for m in p if m.bit_count() == 3])
        assert parity
        bit = parity & -parity
        tail = set(bitlist(parity ^ bit))
        total = sum(quadratic_sum(substitute(p,bit,value),l^bit)[0]
                    for value in (tail,tail|{0}))
        assert k*total == (1 << (h//2))*(1-2*reference(gates,o)[0])
    print('1000 native circuits matched reference and 50 affine scramblings passed',flush=True)


def archive():
    import csv
    from collections import Counter
    from global_study.experiment import HERE, challenge, fingerprint, sha
    totals = Counter()
    for line in (HERE/'predictions.sha256').read_text().splitlines():
        digest,name = line.split()
        path = HERE/name
        assert sha(path.read_bytes()) == digest
        counts = Counter()
        with path.open() as f, (HERE/(path.stem+'_answers.csv')).open() as answers:
            for pred,actual,(track,n,i,g,o) in zip(csv.DictReader(f),csv.DictReader(answers),
                                                    challenge(path.stem),strict=True):
                if pred['label'] != 'UNRESOLVED':
                    continue
                assert pred['sha256'] == fingerprint(g,o)
                assert (actual['track'],int(actual['n']),int(actual['i'])) == (track,n,i)
                result,stats = evaluate(g,o,tables=True)
                if result is not None:
                    assert result == F(actual['reference'])
                counts[actual['actual'],stats['method']] += 1
                totals[actual['actual'] != 'GAP', result is not None] += 1
                print(path.stem,n,i,actual['actual'],stats['remaining'],stats['method'],
                      result,stats.get('width','-'),stats.get('entries','-'))
        print(path.stem, sum(counts.values()), sorted(counts.items()), flush=True)
    assert totals == {(True,True):11, (False,True):29, (False,False):7}


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    exhaustive()
    random_checks()
    print('n flip wires gates terms scope_lower_bound V2 remaining ranks probability')
    for n in (4,8,16,32,64,128):
        for flip in (0,1):
            family(n,flip)
    print('cohort n i label core_bits method result width entries')
    archive()
