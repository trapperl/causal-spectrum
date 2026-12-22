"""Test a generic table learner against exhaustive independent local and global controls."""
from collections import Counter
from itertools import combinations, product
from random import Random
from .invent import learn, solve, encode, bitlist


def fmt(model):
    def term(f):
        return '*'.join('abcdef'[k] if v==1 else f'x{k}_{v}' for k,v in f) or '1'
    return ' and '.join(' + '.join(term(model.features[b.bit_length()-1])
                                  for b in bitlist(law))+' = 0' for law in model.laws)


def examples():
    cases = [('parity',3,lambda a,b,c:a^b^c==0),
             ('one of three',3,lambda a,b,c:a+b+c==1),
             ('product',3,lambda a,b,c:a*b==c),
             ('at least one',3,lambda a,b,c:a+b+c>=1),
             ('exactly one',4,lambda *xs:sum(xs)==1)]
    for name,n,predicate in cases:
        universe = list(product(range(2),repeat=n))
        rows = [t for t in universe if predicate(*t)]
        m = learn([2]*n,rows)
        assert m.exact and all(m.accepts(t)==predicate(*t) for t in universe)
        print(name,'extra',len(m.trace),fmt(m))
        if m.trace:
            print(' first counterexample, XOR witness, new feature',m.trace[0])


def exhaustive():
    points = list(product(range(2),repeat=3))
    c = Counter()
    for mask in range(256):
        rows = [t for i,t in enumerate(points) if mask>>i&1]
        for degree in (1,2,3):
            m = learn([2]*3,rows,degree)
            # Exhaust the entire polynomial family independently. A forbidden
            # point is excluded iff some zero-on-the-table polynomial covers it.
            terms = [f for k in range(degree+1) for f in combinations(range(3),k)]
            bits = [sum(1<<j for j,t in enumerate(points) if all(t[i] for i in f)) for f in terms]
            forms = {0}
            for x in bits:
                forms.update({v^x for v in forms})
            reject = 0
            for v in forms:
                if not v & mask:
                    reject |= v
            assert sum(1<<j for j,t in enumerate(points) if m.accepts(t))==255^reject
            assert m.exact==(reject^255==mask)
            c[degree] += int(m.exact)
            features = list(m.features[:4])
            for target,witness,f in m.trace:
                x = encode(features,target)
                for row in witness:
                    assert row in rows
                    x ^= encode(features,row)
                assert x==0 and target not in rows
                assert sum(encode([f],t) for t in witness+(target,))%2==1
                features.append(f)
    print('exact descriptions among all 256 Boolean ternary relations',dict(c))


def random_checks():
    rng = Random(844037)
    counts = Counter()
    for k in range(400):
        n = rng.randint(1,5)
        sizes = [rng.randrange(1,4) for _ in range(n)]
        tables = []
        for _ in range(rng.randint(1,6)):
            scope = tuple(rng.sample(range(n),rng.randint(1,min(3,n))))
            choices = list(product(*(range(sizes[i]) for i in scope)))
            rows = rng.sample(choices,rng.randint(0 if k%7==0 else 1,len(choices)))
            tables.append((scope,rows))
        truth = [t for t in product(*map(range,sizes))
                 if all(tuple(t[i] for i in scope) in rows for scope,rows in tables)]
        for degree,lift in [(1,False),(2,False),(2,True)]:
            def audit(_,new):
                assert all(all(x in d for x,d in zip(t,new)) for t in truth)
            status,ans,_ = solve(sizes,tables,degree=degree,lift=lift,audit=audit)
            assert status in ('sat','unsat','unknown')
            if status=='sat':
                assert ans in truth
            if status=='unsat':
                assert not truth
            counts[status] += 1
    print('400 small networks in three settings',dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    examples()
    exhaustive()
    random_checks()
