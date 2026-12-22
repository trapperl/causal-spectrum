"""Generate transfer tests after freezing invent.py. Keep all generator data out of solve."""
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import sys

from .invent import solve

def check_freeze():
    root = Path(__file__).parent
    for line in (root/'invent.sha256').read_text().splitlines():
        code,name = line.split()
        if sha256((root/Path(name).name).read_bytes()).hexdigest()!=code:
            raise RuntimeError('freeze mismatch')
    return int((root/'invent.sha256').read_text()[:16],16)


def full_rank(triples,n,p):
    # Independent modular Gaussian elimination used only for ground truth.
    a = [[int(i in row) for i in range(n)] for row in triples]
    for j in range(n):
        pick = next((i for i in range(j,n) if a[i][j]%p),None)
        if pick is None:
            return False
        a[j],a[pick] = a[pick],a[j]
        inv = pow(a[j][j],-1,p)
        for i in range(j+1,n):
            if a[i][j]:
                k = a[i][j]*inv
                a[i] = [(x-k*y)%p for x,y in zip(a[i],a[j])]
    return True


def sample(rng,n,q,masked=False):
    # For odd alphabet 3, triples of all + signs always kill the all-ones
    # direction modulo 3. Negate the last coefficient for that control.
    while True:
        triples = [rng.sample(range(n),3) for _ in range(n)]
        if len({v for t in triples for v in t})==n and full_rank(triples,n,2):
            break
    if q==3:
        # Change the operator to enforce an invertible matrix modulo three.
        # Use the same independent rank test with signed coefficients.
        signs = [1]*n
        for _ in range(500):
            signs = [rng.choice([-1,1]) for t in triples]
            a = [[(s if i==row[-1] else int(i in row)) for i in range(n)]
                 for row,s in zip(triples,signs)]
            for j in range(n):
                pick = next((i for i in range(j,n) if a[i][j]%3),None)
                if pick is None:
                    break
                a[j],a[pick] = a[pick],a[j]
                for i in range(j+1,n):
                    k = a[i][j]*pow(a[j][j],-1,3)
                    a[i] = [(x-k*y)%3 for x,y in zip(a[i],a[j])]
            else:
                break
        else:
            raise RuntimeError('could not sign matrix')
    else:
        signs = [1]*n
    extra = next(t for t in iter(lambda:rng.sample(range(n),3),None)
                 if all(set(t)!=set(u) for u in triples))
    count = 2*n+1 if masked else n
    labels = [rng.sample(range(q),q) for _ in range(count)]
    secret = [rng.randrange(q) for _ in range(n)]
    prefix = []
    def table(args,accept):
        order = rng.sample(range(len(args)),len(args))
        scope = tuple(args[j] for j in order)
        return scope,[tuple(labels[args[j]][values[j]] for j in order)
                      for values in product(range(q),repeat=len(args)) if accept(*values)]
    for index,((i,j,k),s) in enumerate(zip(triples+[extra],signs+[1])):
        rhs = (secret[i]+secret[j]+s*secret[k])%q
        if not masked:
            prefix.append(table([i,j,k],lambda x,y,z:(x+y+s*z)%q==rhs))
        else:
            u,v = rng.sample([t for t in range(n) if t not in (i,j,k)],2)
            secret.append(secret[i]^(secret[u]&secret[v]))
            prefix.append(table([i,u,v,n+index],lambda x,a,b,t:t==x^(a&b)))
            prefix.append(table([j,k,u,v,n+index],lambda y,z,a,b,t:y^z^t^(a&b)==rhs))
    scope,rows = prefix[-1]
    shifted = [tuple((v+1)%q if j==0 else v for j,v in enumerate(t)) for t in rows]
    if masked:
        # A changed auxiliary mask input need not flip the output. Flip t.
        shifted = [tuple(v^(j==2*n) for j,v in zip(scope,t)) for t in rows]
    expected = tuple(perm[x] for perm,x in zip(labels,secret,strict=True))
    assert all(tuple(expected[j] for j in s) in r for s,r in prefix)
    assert tuple(expected[j] for j in scope) not in shifted
    yield (q,)*count,prefix,expected
    yield (q,)*count,prefix[:-1]+[(scope,shifted)],None


def cases():
    seed = check_freeze()
    for tag,n,q in [('A',11,3),('A',11,4),('A',11,8),('A',41,4),
                    ('B',9,2),('B',13,2),('B',25,2)]:
        rng = Random(f'{seed}/{tag}/{n}/{q}')
        for sizes,rows,truth in sample(rng,n,q,tag=='B'):
            yield (tag,n,q,'unique' if truth else 'impossible'),sizes,rows,truth


def previous(sizes,rows):
    from .encodings_xor import tables
    from .universal import enhanced
    from .transforms import transform
    p = tables(sizes,rows)
    r = transform(p.rows,p.target)
    if r.status=='unknown':
        r = enhanced(p.rows,p.target,search=False)
    return r.status,p.decode(r)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for label,sizes,rows,truth in cases():
        if '--previous' in sys.argv:
            if label[:2]!=('B',9):
                continue
            status,ans = previous(sizes,rows)
            assert status=='unknown' or (status=='sat')==bool(truth) and ans==truth
            print(*label,'previous',status,flush=True)
            continue
        for d,lift in [(1,False),(2,False)]+([(2,True)] if label[0]=='B' else []):
            rounds = []
            def audit(old,new):
                if truth:
                    assert all(x in dom for x,dom in zip(truth,new))
                rounds.append(max(map(len,new)))
            status,ans,stats = solve(sizes,rows,degree=d,lift=lift,audit=audit)
            assert status=='unknown' or (status=='sat')==bool(truth) and ans==truth
            print(*label,'degree',d,'lift',lift,status,'max domains',rounds,stats,flush=True)
