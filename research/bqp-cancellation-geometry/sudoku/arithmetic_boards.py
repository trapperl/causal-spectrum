"""Only the test generator knows the modular law or the location of the switch."""
from collections import defaultdict
from itertools import product
from random import Random
from .arithmetic import strip
from .unique_family import torus, system, Board, compile_graph


def charged(m,q):
    edges,star = torus(m)
    clauses = []
    values = [False]
    def variable(bit):
        values.append(bit)
        return len(values)-1
    neg = [[variable(True) for a in range(q)] for e in edges]
    for v,incident in enumerate(star):
        dummy = variable(True)
        clauses.append([dummy,0])
        opts = []
        for x in product(range(q),repeat=4):
            if sum(a*s for a,(_,s) in zip(x,incident))%q == (v==0):
                opts.append((x,variable(False)))
        clauses.append([dummy]+[j for x,j in opts])
        for i,(e,_) in enumerate(incident):
            for a in range(q):
                clauses.append([neg[e][a]]+[j for x,j in opts if x[i]==a])
    return clauses,values


def run(m,q,shuffle=False):
    if q==3:
        clauses,values = system(m)
        assert (clauses,values) == charged(m,q)
    else:
        clauses,values = charged(m,q)
    graph = compile_graph(clauses,values)
    board = Board(graph)
    r,c = board.source_cell(graph)
    flag = (r,c//board.box)
    del graph
    rows,cols = defaultdict(set),defaultdict(set)
    for i,j in board.holes:
        a = board.latin(i,j)
        rows[i].add(a)
        cols[j].add(a)
    holes = board.holes
    translate = lambda ij: ij
    recolor = lambda a: a
    if shuffle:
        rng = Random(15218)
        def permute(keys):
            a = sorted(keys)
            return dict(zip(a,rng.sample(a,len(a))))
        rp,cp = permute(rows),permute(cols)
        colors = permute(set().union(*rows.values()))
        translate = lambda ij: (rp[ij[0]],cp[ij[1]])
        recolor = colors.__getitem__
        rows = {rp[i]:set(map(recolor,v)) for i,v in rows.items()}
        cols = {cp[j]:set(map(recolor,v)) for j,v in cols.items()}
        holes = set(map(translate,holes))
    # Only positions and unordered missing-symbol sets enter this call.
    result,periods,stats = strip(holes,rows,cols)
    assert periods[translate(flag)]==q
    assert len(result)==len(holes)
    assert all(result[translate(ij)]==recolor(board.latin(*ij)) for ij in board.holes)
    print('side',m,'relabeled',shuffle,'flag period',periods[translate(flag)],stats,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for q in [2,3,4,5]:
        run(3,q,True)
    run(13,3)
