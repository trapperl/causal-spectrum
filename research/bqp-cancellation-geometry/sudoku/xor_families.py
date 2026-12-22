"""Families checking compression, order independence and the degree obstruction."""
from .xor_solver import solve, closure
from . import xor_moments as moments
from .xor_solver import affine, scores


def cycle(q,forbidden):
    """Each factor places its value at both ends of a cycle."""
    bits = (q-1).bit_length()
    n = len(forbidden)
    return tuple(tuple(sorted((x<<(i*bits))^(x<<(((i+1)%n)*bits))
                              for x in range(q) if x not in excluded))
                 for i,excluded in enumerate(forbidden))


def flags(n,shared=True,both=False,copies=1):
    """Each occurrence has a shared flag z and a local nuisance bit y_i."""
    size = 2*n*copies*(2 if both else 1)
    blocks = []
    masks = []
    for count in ([0,1] if both else [0])*copies:
        for i in range(n):
            for a in (0,1):
                blocks.append((count,i,a))
                index = len(blocks)-1
                label = 0 if shared else i
                masks.append((label,index,i))
    # A chain of equalities for each collection of identical copies.
    bits = [[0,0] for _ in range(size)]
    last = {}
    k = 0
    for j,(z,_,y) in enumerate(masks):
        for slot,label in enumerate((z,y)):
            if (slot,label) in last:
                b = 1<<k
                bits[last[slot,label]][slot] |= b
                bits[j][slot] |= b
                k += 1
            last[slot,label] = j
    return tuple(tuple(sorted(z*Z ^ y*Y for z in range(2) for y in range(2)
                              if (z,y)!=(count,a)))
                 for (count,_,a),(Z,Y) in zip(blocks,bits))


def run():
    # Neither list has a period. Their sum has all four values.
    rows = ((0,1,2),(0,1,2))
    assert not closure(rows,0,1)[2]
    assert sum(len(s) for _,_,_,s in closure(rows,0,2)[2])==2
    print('two aperiodic lists together release two bits')
    for q in (8,16,32):
        for m in (q-1,q,q+1):
            rows = cycle(q,[{i%(q-1)} for i in range(m)])
            ans = solve(rows,search=False,degree=0)
            assert ans.status=='sat' and not ans.stats.get('period_rank')
            assert ans.stats.get('tree_bits') or ans.stats.get('rounded_bits')
            print('cycle',q,m,ans.status,ans.stats)
        rows = cycle(q,[{i} for i in range(q)])
        ans = solve(rows,search=False,degree=0)
        assert ans.status=='unsat' and ans.stats['tree_refutations']
        print('cycle all forbidden',q,ans.status,ans.stats)
    for n in (4,8,16):
        for both in (False,True):
            rows = flags(n,both=both)
            ans = solve(rows,search=False,max_terms=None)
            assert ans.status==('unsat' if both else 'sat')
            assert ans.stats.get('exact_unions') and ans.stats['success_probability']==('0' if both else '1/2')
            print('shared flag',n,'both',both,ans.status,ans.stats,flush=True)
    for n in (2,3):
        rows = flags(n,shared=False)
        point,local,dim = affine(rows,0)
        active,cost = scores(rows,point,local)
        idx = [i for i,c in enumerate(cost) if c]
        assert moments.polynomial(rows,point,local,idx,n-1) is None
        _,prob = moments.polynomial(rows,point,local,idx,n)
        assert prob==1/(1<<n)
        print('independent flags',n,'first exact degree',n,'success fraction',prob)
    for n in (4,8,16):
        rows = flags(n,shared=False,copies=2)
        ans = solve(rows,search=False,max_terms=None,condition=True)
        assert ans.status=='sat' and ans.stats['slice_deletions']==4*n
        print('independent flags',n,'degree-one slices',ans.stats,flush=True)
    # K(r,r), encoded without per-edge relation tables. 0 is the forbidden color.
    for r in (3,5,8):
        left = [sum(1<<(2*(r*i+j)) for j in range(r)) for i in range(r)]
        right = [sum(1<<(2*(r*i+j)) for i in range(r)) for j in range(r)]
        edges = [1<<(2*i) for i in range(r*r)]
        groups = tuple(tuple(m*x for x in (1,2,3)) for m in left+right+edges)
        ans = solve(groups,search=False,degree=0)
        assert ans.status=='unknown' and not ans.stats.get('period_rank')
        print('complete bipartite',r,'by',r,'linear and tree pass',ans.status,ans.stats)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    run()
