"""A gate-only compiler test on a concatenated three-bit memory.

The reference is entangled with the encoded bit. Environment wires are retained,
so their orthogonal labels give the desired classical bit-flip mixture on data.
Run with assertions enabled. No packages beyond the project's own modules.
"""
from fractions import Fraction as F
from itertools import product
from random import Random

from bqp_experiment_v5 import decision_polynomial, reference
from parity_sets import find_parities
from promise_width import affine_sum, evaluate, hidden_direction
from global_measurement import _signed_sum


def balanced(level):
    if level == 0:
        return None
    return (balanced(level-1),)*3


def leaves(tree):
    return 1 if tree is None else sum(map(leaves,tree))


def circuit(tree, shared=False, complement=False):
    """Return gates, measured wire, wire count. Leaves are numbered left to right."""
    n = leaves(tree)
    env = n+1 if shared else 2*n
    ref = env+n
    g = [('H',q) for q in range(env+1)]
    g += [('CX',env,q) for q in range(env+1,ref+1)]
    for i in range(n):
        a,b = (0,i+1) if shared else (2*i,2*i+1)
        g.append(('CCX',a,b,env+i))
    next_data = iter(range(env,ref))

    def decode(node):
        if node is None:
            return next(next_data)
        a,b,c = map(decode,node)
        g.extend([('CX',a,b), ('CX',a,c), ('CCX',b,c,a)])
        return a

    out = decode(tree)
    g.append(('CX',ref,out))
    if complement:
        g.append(('X',out))
    return g,out,ref+1


def independent(tree):
    """Direct probability by disjoint subtrees. Independent errors only."""
    if tree is None:
        return F(1,4)
    a,b,c = map(independent,tree)
    return a*b+a*c+b*c-2*a*b*c


def transfer(tree):
    """Two integer partial sums per subtree of the core, including root pair."""
    if tree is None:
        return (4,2)
    a,b,c = map(transfer,tree)
    def value(q):
        result = 0
        for j,k in product(range(2), repeat=2):
            if q == 0 and (j or k):
                continue
            pair = 4 if q == 0 else 2*(-1)**(j*k)
            result += pair*a[q^j^k]*b[j]*c[k]
        return result
    return value(0),value(1)


def from_transfer(tree):
    n = leaves(tree)
    null,sign = transfer(tree)
    assert null == 1 << (3*n-1)
    return (1-F(sign,null))/2


def canonical(tree):
    """Construct the predicted polynomial with root pair summed. For small checks."""
    p = set()
    nxt = 0

    def fresh():
        nonlocal nxt
        nxt += 1
        return 1 << (nxt-1)

    def visit(node, q, root=False):
        if node is not None:
            j,k = fresh(),fresh()
        if root:
            p.add(j|k)
        else:
            a,b = fresh(),fresh()
            p.update(a|b|bit for bit in q)
            if node is not None:
                p.update([a|j,b|k])
        if node is not None:
            visit(node[0],q ^ {j,k})
            visit(node[1],{j})
            visit(node[2],{k})

    visit(tree,{0},True)
    return frozenset(p),(1 << nxt)-1


def inspect(tree):
    n = leaves(tree)
    g,o,_ = circuit(tree)
    poly,live,h = decision_polynomial(g,o)
    p,l,scale = affine_sum(poly,live)
    assert l.bit_count() == 4*n-4
    assert scale == 1 << (h//2-(3*n-2))
    assert not hidden_direction(p,l)
    q,w = canonical(tree)
    assert w.bit_count() == l.bit_count() and not hidden_direction(q,w)
    if n <= 9:
        z = _signed_sum(q,w,0,2_000_000,16,{})
        assert z == transfer(tree)[1]//2
    if n == 3:
        report = find_parities(p,2,probes=None)
        assert len(report.forms) == 2


def checks():
    for level in (0,1):
        for shared,flip in product([False,True],repeat=2):
            tree = balanced(level)
            g,o,_ = circuit(tree,shared,flip)
            value,_ = evaluate(g,o,tables=True)
            assert value == reference(g,o)[0]
            expected = F(1,4) if shared else independent(tree)
            assert value == (1-expected if flip else expected)
    print('8 small circuit comparisons passed including complementary outputs')
    rng = Random(85311)
    for case in range(60):
        forest = [None]*(3+2*(case % 9))
        while len(forest) > 1:
            rng.shuffle(forest)
            forest[-3:] = [tuple(forest[-3:])]
        tree, = forest
        inspect(tree)
        assert from_transfer(tree) == independent(tree)
        for shared in (False,True):
            g,o,_ = circuit(tree,shared,case%2)
            value,stats = evaluate(g,o,tables=True)
            expected = F(1,4) if shared else independent(tree)
            assert value == (1-expected if case%2 else expected)
            assert stats['remaining'] == (0 if shared else 4*leaves(tree)-4)
    print('60 randomized trees, 120 circuit comparisons passed')


def panel(max_level=5):
    print('levels data model wires gates initial core method peak_scope entries failure')
    for level in range(1,max_level+1):
        tree = balanced(level)
        n = leaves(tree)
        for shared in (False,True):
            g,o,wires = circuit(tree,shared)
            value,s = evaluate(g,o,tables=True)
            expected = F(1,4) if shared else independent(tree)
            assert value == expected
            if not shared:
                assert from_transfer(tree) == expected
            assert s['remaining'] == (0 if shared else 4*n-4)
            print(level,n,'shared' if shared else 'independent',wires,len(g),
                  s['original'],s['remaining'],s['method'],s.get('width',0),
                  s.get('entries',0),format(float(value),'.12g'),flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    checks()
    panel()
