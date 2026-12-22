"""Fresh 14-vertex comparison after the second freeze."""
from itertools import product
from hashlib import sha256
from pathlib import Path
from random import Random

from .invent_engine import decide
from .invent_transfer import previous, check_freeze, cases


def setup():
    check_freeze()
    root = Path(__file__).parent
    for line in (root/'invent_second.sha256').read_text().splitlines():
        code,name = line.split()
        if sha256((root/Path(name).name).read_bytes()).hexdigest()!=code:
            raise RuntimeError('second freeze mismatch')
    seed = int(sha256((root/'invent_engine.py').read_bytes()).hexdigest(),16)
    rng = Random(seed)
    edges = [(i,7+(i+d)%7) for i in range(7) for d in (0,1,3)]
    code = [rng.sample(range(3),3) for _ in edges]
    for charge in (0,1):
        tables = []
        for v in range(14):
            scope = tuple(j for j,e in enumerate(edges) if v in e)
            allowed = [t for t in product(range(3),repeat=3)
                       if sum((1 if edges[j][0]==v else -1)*code[j][x]
                              for j,x in zip(scope,t))%3==charge*(v==0)]
            tables.append((scope,allowed))
        yield charge,(3,)*len(edges),tables


def check(ans,expected,tables):
    if ans is not None:
        assert expected=='sat'
        assert all(tuple(ans[i] for i in scope) in rows for scope,rows in tables)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for charge,sizes,tables in setup():
        expected = 'unsat' if charge else 'sat'
        result = decide(sizes,tables)
        print('charge',charge,'engine',result,flush=True)
        assert result['status']==expected
        check(result['answer'],expected,tables)
        status,ans = previous(sizes,tables)
        assert status in (expected,'unknown')
        check(ans,expected,tables)
        print('charge',charge,'previous',status,flush=True)
    for label,sizes,tables,truth in cases():
        result = decide(sizes,tables)
        assert result['status']==('sat' if truth else 'unsat') and result['answer']==truth
    print('14 earlier generated cases passed in public pipeline')
