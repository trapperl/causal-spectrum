"""Fresh transfer generation after the alphabet freeze."""
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random

from .alphabets import compile_tables, verify_encoding, valid
from .invent_engine import decide


def freeze():
    root = Path(__file__).parent
    for line in (root/'alphabet.sha256').read_text().splitlines():
        code,path = line.split()
        if sha256((root/Path(path).name).read_bytes()).hexdigest()!=code:
            raise RuntimeError('freeze mismatch')
    return sha256((root/'alphabets.py').read_bytes()).hexdigest()


def invertible(scopes,signs,n,p):
    matrix = [[dict(zip(scope,coeff)).get(i,0) for i in range(n)]
              for scope,coeff in zip(scopes,signs)]
    for i in range(n):
        pivot = next((j for j in range(i,n) if matrix[j][i]%p),None)
        if pivot is None:
            return False
        matrix[i],matrix[pivot] = matrix[pivot],matrix[i]
        for j in range(i+1,n):
            k = matrix[j][i]*pow(matrix[i][i],-1,p)
            matrix[j] = [(a-k*b)%p for a,b in zip(matrix[j],matrix[i])]
    return True


def make(n,q,seed=None):
    rng = Random(f'{seed or freeze()}/{n}/{q}')
    pool = list(combinations(range(n),3))
    for attempt in range(100000):
        scopes = rng.sample(pool,n+1)
        use = {tuple(j for j,s in enumerate(scopes[:n]) if i in s) for i in range(n)}
        if len(use)!=n or min(map(len,use))<2:
            continue
        signs = [tuple(rng.choice((-1,1)) for _ in s) for s in scopes]
        if invertible(scopes[:n],signs[:n],n,2 if q==4 else q):
            break
    else:
        raise ArithmeticError('failed to sample full rank')
    d = 2 if q==3 else 3
    perm = rng.sample(range(2*n),2*n)
    dims = [0]*(2*n)
    code = {}
    blocks = []
    for i in range(n):
        x,y = perm[2*i:2*i+2]
        dims[x],dims[y] = 2,d
        block = tuple(sorted((x,y)))
        blocks.append(block)
        labels = list(range(q))+[rng.randrange(q) for _ in range(2*d-q)]
        rng.shuffle(labels)
        code[block] = dict(zip(product(*(range(dims[k]) for k in block)),labels))
    secret = [rng.randrange(q) for _ in range(n)]
    tables = []
    for scope,coeff in zip(scopes,signs):
        cols = tuple(rng.sample([k for i in scope for k in blocks[i]],6))
        rhs = sum(c*secret[i] for c,i in zip(coeff,scope))%q
        choices = [[],[]]
        for t in product(*(range(dims[k]) for k in cols)):
            x = dict(zip(cols,t))
            vals = [code[blocks[i]][tuple(x[j] for j in blocks[i])] for i in scope]
            residual = (sum(c*z for c,z in zip(coeff,vals))-rhs)%q
            if residual in (0,1):
                choices[residual].append(t)
        tables.append((cols,choices[0]))
    yield tuple(dims),tuple(tables),code,'sat'
    yield tuple(dims),tuple(tables[:-1]+[(cols,choices[1])]),code,'unsat'


def run(sizes,data,code,truth,noise=False):
    raw = decide(sizes,data)
    enc = compile_tables(sizes,data)
    unmerged = compile_tables(sizes,data,merge=False)
    assert verify_encoding(sizes,data,enc)
    def apply(model):
        r = decide(model.sizes,model.tables)
        if r['status']=='sat':
            assert valid(sizes,data,model.decode(r['answer']))
        return r['status']
    bundled = apply(unmerged)
    compressed = apply(enc)
    if raw['status']=='sat':
        assert valid(sizes,data,raw['answer'])
    assert all(k in (truth,'unknown') for k in (raw['status'],bundled,compressed))
    recovered = 0
    for s in enc.symbols:
        if s.positions not in code:
            continue
        fn = code[s.positions]
        expected = {frozenset(p for p,y in fn.items() if y==c) for c in fn.values()}
        recovered += expected==set(map(frozenset,s.classes))
    print('noise' if noise else 'test',len(code),len(set(next(iter(code.values())).values())),
          truth,'raw',raw['status'],'grouped',bundled,'quotient',compressed,
          'classes',recovered,'rows',sum(len(r) for _,r in data),
          sum(len(r) for _,r in enc.tables),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for n in (7,11):
        for q in (3,4,5):
            for case in make(n,q):
                run(*case)
    for sizes,data,code,truth in make(7,3):
        extra = tuple(((i,),[(j,) for j in range(d)]) for i,d in enumerate(sizes))
        run(sizes,data+extra,code,truth,True)
