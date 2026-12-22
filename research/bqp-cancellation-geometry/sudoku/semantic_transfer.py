"""Second transfer test on shuffled tables containing independent constraints."""
from hashlib import sha256
from pathlib import Path
from random import Random
from .alphabet_transfer import make,freeze
from .alphabets import valid, compile_tables, verify_encoding
from .semantic_blocks import semantic,expose
from .invent_engine import decide


def seed():
    freeze()
    root = Path(__file__).parent
    for line in (root/'semantic.sha256').read_text().splitlines():
        code,path = line.split()
        if sha256((root/Path(path).name).read_bytes()).hexdigest()!=code:
            raise RuntimeError('freeze mismatch')
    return sha256((root/'semantic_blocks.py').read_bytes()).hexdigest()


def disguise(sizes,tables,code):
    rng = Random(f'{seed()}/alias/{len(code)}')
    borrowed = {}
    def assign(block,seen):
        options = [j for j,(scope,_) in enumerate(tables) if block[0] not in scope]
        rng.shuffle(options)
        for j in options:
            if j not in seen:
                seen.add(j)
                if j not in borrowed or assign(borrowed[j],seen):
                    borrowed[j] = block
                    return True
        return False
    for block in code:
        if not assign(block,set()):
            raise ValueError('no matching')
    dims = list(sizes)
    data = []
    for j,(scope,rows) in enumerate(tables):
        if j not in borrowed:
            borrowed[j] = rng.choice([b for b in code if b[0] not in scope])
        i = borrowed[j][0]
        perm = rng.sample(range(sizes[i]),sizes[i])
        inputs = scope+(i,len(dims))
        dims.append(sizes[i])
        order = rng.sample(range(len(inputs)),len(inputs))
        out = [tuple((t+(x,y))[k] for k in order) for t in rows for x,y in enumerate(perm)]
        rng.shuffle(out)
        data.append((tuple(inputs[k] for k in order),tuple(out)))
    return tuple(dims),tuple(data)


def inspect(sizes,tables,code):
    enc = compile_tables(sizes,tables)
    assert verify_encoding(sizes,tables,enc)
    hits = 0
    for s in enc.symbols:
        if s.positions in code:
            f = code[s.positions]
            expected = {frozenset(p for p,y in f.items() if y==c) for c in f.values()}
            hits += expected==set(map(frozenset,s.classes))
    return enc,hits


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for n in (7,11):
        for sizes,data,code,truth in make(n,3,seed()):
            dims,mixed = disguise(sizes,data,code)
            enc,old_hits = inspect(dims,mixed,code)
            old = decide(enc.sizes,enc.tables)
            assert old['status'] in (truth,'unknown')
            if old['status']=='sat':
                assert valid(dims,mixed,enc.decode(old['answer']))
            new = semantic(dims,mixed)
            exposed,_,_ = expose(dims,mixed)
            _,hits = inspect(dims,exposed,code)
            if new['status']=='sat':
                assert valid(dims,mixed,new['answer'])
            assert new['status'] in (truth,'unknown')
            print(n,truth,'first',old['status'],old_hits,'revised',new['status'],hits,
                  new['structure'],flush=True)
