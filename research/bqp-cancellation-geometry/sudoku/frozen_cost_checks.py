"""Proof checks for the unchanged complete.solve. Run from its parent directory."""
from collections import defaultdict
from hashlib import sha1
from itertools import product
import json
from pathlib import Path


def verify_sources():
    here = Path(__file__).resolve().parent
    lock = json.loads((here / 'frozen_solver.json').read_text())
    for path, expected in lock['git_blob_sha1'].items():
        body = (here.parent / path).read_bytes()
        digest = sha1(b'blob ' + str(len(body)).encode() + b'\0' + body).hexdigest()
        if digest != expected:
            raise RuntimeError('source differs from frozen git blob: ' + path)
    from . import complete
    assert complete.solve.__kwdefaults__ == lock['defaults']
    print('Frozen', lock['entry'], lock['commit'], len(lock['git_blob_sha1']), 'Git blobs matched')


def latin(b, d):
    """Two d by d subsquares on the same symbols, separated in both axes."""
    from . import bands
    if not (b == 2*d or b >= 3*d):
        raise ValueError('need an empty remainder or at least d extra positions')
    grid = [[None]*b for _ in range(b)]
    for start, size in ((0,d), (d,d), (2*d,b-2*d)):
        for i in range(size):
            for x in range(d):
                grid[start+i][start+(x-i) % size] = x
    for x in range(d,b):
        match = bands.matching([[j for j,v in enumerate(row) if v is None] for row in grid])
        for i,j in enumerate(match):
            assert grid[i][j] is None
            grid[i][j] = x
    assert all(set(row) == set(range(b)) for row in grid + list(zip(*grid)))
    return grid


def example(b, d, rectangles=None):
    """None uses the asymptotic Latin family. An integer gives a tractable control."""
    from . import bands
    assert d >= 4
    n, k = b*b, d*d
    square = latin(b,d)
    def cell(i,j,s,t):
        return (i*b+j)*n+s*b+t
    def digit(a,c):
        return 1 + b*a + c
    grid = [digit(square[j][s], square[i][t]) for i,j,s,t in product(range(b), repeat=4)]
    assert bands.masks(grid,n,b)
    if rectangles is None:
        first = {cell(i,j,s,t) for i,j,s,t in product(range(d),repeat=4) if s >= 2}
        h = k-d
    else:
        assert d % 2 == 0 and 0 <= rectangles <= k//2
        h = 4
        first = set()
        for r in range(rectangles):
            i,x = divmod(r,d//2)
            for j,s in product((x,x+d//2), ((-x)%d,(-x+d//2)%d)):
                pos = cell(i,j,s,(-i)%d)
                assert grid[pos] in (digit(0,0),digit(d//2,0))
                first.add(pos)
        assert len(first) == 4*rectangles
    for pos in first:
        grid[pos] = 0
    second = set()
    for i,j,s,t in product(range(d),repeat=4):
        pos = cell(i+d,j+d,s+d,t+d)
        row,col = i*d+j,s*d+t
        # Number the k symbols by 1..k inside the second component.
        label = 0
        if row == 0 and col >= h:
            label = col+1
        if s*d < h and row == s+1 and t == 0:
            label = h
        grid[pos] = digit(*divmod(label-1,d)) if label else 0
        if not label:
            second.add(pos)
    assert n > 25 and grid.count(0) == len(first)+len(second) > 4*n
    assert not bands.blank_bands(grid,n,b) and not bands.blank_bands(bands.transpose(grid,n),n,b)
    rows,cols,boxes = bands.masks(grid,n,b)
    def options(pos):
        r,c = divmod(pos,n)
        return ((1<<n)-1) & ~(rows[r] | cols[c] | boxes[r//b*b+c//b])
    a = max((options(p).bit_count() for p in first),default=0)
    z = min(options(p).bit_count() for p in second)
    assert a < z == h-1
    assert all(options(cell(d,d,d+c//d,d+c%d)) ==
               sum(1 << (digit(*divmod(x,d))-1) for x in range(h-1)) for c in range(h))
    return tuple(grid),a,z


def check_general():
    from . import complete
    print('Structural checks only: side, blanks, max choices in first, min in second')
    for b,d in [(8,4),(12,6),(18,6),(19,6),(20,6),(21,7)]:
        grid,a,z = example(b,d)
        assert a == d*d-2*d
        print(b*b,grid.count(0),a,z)
    print('Unmodified solve(grid): side, rectangles, blanks, nodes, predicted, result')
    for b,d,values in [(8,4,range(4,9)), (12,6,range(0,11))]:
        for r in values:
            grid,_,_ = example(b,d,r)
            answer = complete.solve(grid)
            predicted = 11*2**r-1
            assert answer.method == 'cell search' and answer.status == 'impossible'
            assert answer.nodes == predicted
            print(b*b,r,grid.count(0),answer.nodes,predicted,answer.status)


def strip_source(r,m=26):
    """r early independent clauses, the m by m array, then a repeated variable."""
    a = 3*r
    return ([(3*i,3*i+1,3*i+2) for i in range(r)] +
            [(a+i,a+m+j,a+2*m+i*m+j) for i in range(m) for j in range(m)] +
            [(-1,-1,-1)])


def check_strip(r,m):
    """Compact check. Do not allocate q**4 cells or the original parity masks."""
    from . import sparse_strip as ss, strip_decision as sd, profile_solver
    clauses = strip_source(r,m)
    g,names = ss.compile_triples(clauses)
    groups = list(sd.strip_groups(g.palette,g.palette,g.color))
    labels,rules = sd.contract(groups)
    var = {name:labels[i,j,1] for name,(i,j) in zip(names,g.source,strict=True)}
    assert len({abs(x) for x in var.values()}) == len(names)
    assert set(map(abs,labels.values())) == set(map(abs,var.values()))
    assert set(rules) == {tuple(sorted(var[x] for x in row)) for row in clauses}
    wide = sorted((i,j) for i,j in g.color if len(set(g.palette[i]) & set(g.palette[j])) == 3)
    assert len(wide) == 2*len(clauses)
    assert all((2*i,2*i+1) in g.color and (2*i+1,2*i) in g.color
               for i in range(len(clauses)))
    # Assign every source true. Binary cells use one digit and ternary
    # cells use all three. Every group must have odd coverage.
    true = set(var.values())
    assert all(sum(labels[x] in true for x in group) % 2 for group in groups)
    # Coordinate compression: link each ternary flag to the first occurrence
    # of its variable by an XOR equality. Check the actual recovered flags.
    refs = defaultdict(list)
    rows = [[0]*3 for _ in wide]
    for i,(a,b) in enumerate(wide):
        assert (a,b) == (i,i^1)
        assert sorted(labels[a,b,c] for c in range(3)) == sorted(var[x] for x in clauses[i//2])
        for c in range(3):
            refs[labels[a,b,c]].append((i,c))
    bit = 1
    for occurrences in refs.values():
        x,y = occurrences[0]
        for i,c in occurrences[1:]:
            rows[x][y] ^= bit
            rows[i][c] ^= bit
            bit <<= 1
    report = profile_solver.select(rows,0,4096)
    if m == 26:
        assert report.count is None and report.peak == 4096
    else:
        assert report.count == 0
    print('Compact strip',r,m,'holes',len(g.color),'ternary cells',len(wide),
          'peak',report.peak,'count',report.count)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    verify_sources()
    check_general()
    check_strip(4,3)
    check_strip(4,26)
