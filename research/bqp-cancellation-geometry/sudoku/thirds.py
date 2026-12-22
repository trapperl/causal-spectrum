"""Ordinary exact-one equations over F3 on a compressed list of Sudoku holes.

Solver receives only blank positions (opaque row and column indices) and the
missing symbols in each row and column. Colors index digits by 1 + color*box.
In this strip the box constraints repeat column constraints.
"""
from array import array
from collections import defaultdict, Counter
from .unique_family import Board, system, compile_graph


class Signs:
    """Use s=1-2x. A two-candidate group gives s_i=-s_j."""
    def __init__(self):
        self.link = array('i',[0])
        self.long = []

    def group(self,ids):
        if len(ids)!=2:
            self.long.append(ids)
            return
        a,b = map(self.find,ids)
        if abs(a)==abs(b):
            if a==b:
                self.long.append(ids)
        else:
            self.link[abs(a)] = b if a<0 else -b

    def find(self,i):
        p = self.link
        j = i
        while abs(j)!=p[abs(j)]:
            j = p[j] if j>0 else -p[-j]
        p[i] = j
        return j

    def add(self,size):
        first = len(self.link)
        self.link.extend(range(first,first+size))
        self.group(tuple(range(first,first+size)))
        return first


def groups(holes,rows,cols):
    # Give each eligible (cell, symbol) a numbered variable.
    d = Signs()
    starts = {}
    for i,j in sorted(holes):
        starts[i,j] = d.add(len(rows[i]&cols[j]))
    for side in (0,1):
        previous = None
        for i,j in sorted(holes,key=lambda x:x[side]):
            v = j if side else i
            if previous!=v:
                if previous is not None:
                    for values in bucket.values():
                        d.group(values)
                bucket = {a:[] for a in (cols if side else rows)[v]}
                previous = v
            for ix,a in enumerate(sorted(rows[i]&cols[j]),starts[i,j]):
                bucket[a].append(ix)
        for values in bucket.values():
            d.group(values)
    return d,starts


def eliminate(d):
    # Keep high-occurrence variables late. Only report constant pivot equations.
    rows = [tuple(d.find(x) for x in ids) for ids in d.long]
    return eliminate_rows(rows,1)


def eliminate_rows(rows,total):
    """Each row sums to total modulo three. Return forced signs 1-2x."""
    from .arithmetic import Inconsistent
    degree = Counter(abs(x) for row in rows for x in row)
    order = {x:i for i,x in enumerate(sorted(degree,key=lambda j:(degree[j],j)))}
    piv = {}
    forced = {}
    for eq in rows:
        row = {}
        for x in eq:
            j = order[abs(x)]
            row[j] = (row.get(j,0)+(1 if x>0 else -1))%3
        row = {j:c for j,c in row.items() if c}
        rhs = (len(eq)-2*total)%3
        while row:
            i = min(row)
            a = row[i]
            if i not in piv:
                piv[i] = ({j:(v*a)%3 for j,v in row.items()},(a*rhs)%3)
                break
            old,r = piv[i]
            rhs = (rhs-a*r)%3
            for j,c in old.items():
                v = (row.get(j,0)-a*c)%3
                if v:
                    row[j] = v
                else:
                    row.pop(j,None)
        else:
            if rhs:
                raise Inconsistent("incompatible equations modulo three")
    for i in sorted(piv,reverse=True):
        row,rhs = piv[i]
        if all(j==i or j in forced for j in row):
            forced[i] = (rhs-sum(a*forced[j] for j,a in row.items() if j!=i))%3
    return {x:forced[i] for x,i in order.items() if i in forced}


def propagate(d,fixed):
    """Use single choices after the linear pass. Revisit only affected groups."""
    equations = [tuple(d.find(x) for x in ids) for ids in d.long]
    hits = defaultdict(list)
    for i,row in enumerate(equations):
        for x in row:
            hits[abs(x)].append(i)
    queue = list(range(len(equations)))
    while queue:
        row = equations[queue.pop()]
        unknown = [x for x in row if abs(x) not in fixed]
        ones = sum(fixed.get(abs(x))==(2 if x>0 else 1) for x in row)
        assert ones<=1 and (ones or unknown)
        if ones or len(unknown)==1:
            for x in unknown:
                value = (1 if ones else 2)*(1 if x>0 else -1)%3
                if abs(x) in fixed:
                    assert fixed[abs(x)]==value
                else:
                    fixed[abs(x)] = value
                    queue.extend(hits[abs(x)])


def solve(holes,rows,cols):
    d,starts = groups(holes,rows,cols)
    fixed = eliminate(d)
    print('candidates',len(d.link)-1,'groups larger than two',len(d.long),
          'fixed sign components found',len(fixed),flush=True)
    first = set(fixed)
    propagate(d,fixed)
    initial = 0
    result = {}
    for (i,j),start in starts.items():
        for ix,a in enumerate(sorted(rows[i]&cols[j]),start):
            s = d.find(ix)
            if abs(s) in fixed:
                v = (fixed[abs(s)]*(1 if s>0 else -1))%3
                assert v in (1,2)
                if v==2:
                    assert (i,j) not in result
                    result[i,j] = a
                    initial += int(abs(s) in first)
    print("cells forced by the initial linear pass",initial)
    return result


def run(m=13):
    graph = compile_graph(*system(m))
    board = Board(graph)
    flag = board.source_cell(graph)
    del graph
    # These sets are exactly the complements of the given digits on the strip.
    # Compute them by the compact Latin rule instead of visiting every clue.
    rows,cols = defaultdict(set),defaultdict(set)
    for i,j in board.holes:
        a = board.latin(i,j)
        rows[i].add(a)
        cols[j].add(a)
    fixed = solve(board.holes,rows,cols)
    print('after single choices',len(fixed),'of',len(board.holes))
    assert len(fixed)==len(board.holes)
    assert fixed[flag[0],flag[1]//board.box]==0
    assert all(board.latin(*loc)==v for loc,v in fixed.items())
    print('flag digit 1 recovered, all reported digits verified')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
