"""Compile a resource conflict graph to a guarded, standard square-box Sudoku."""
from .capacity import ternary
from .unique_family import compile_graph, Board


def circular(n,jumps=(1,4)):
    return {tuple(sorted((i,(i+d)%n))) for i in range(n) for d in jumps}


def mixed():
    return circular(17)|{(a+17,b+17) for a,b in circular(7,(1,))}|{(0,17)}


def system(n,edges,p,chain=True):
    if any(not 0<=a<b<n for a,b in edges):
        raise ValueError('simple undirected edges with increasing endpoints required')
    values = [False,True]+[False]*(n*p)
    eqs = [(0,1)]
    blocked = sorted(set(edges)|{(b,a) for a,b in edges}|{(i,i) for i in range(n)})
    for i in range(p):
        eqs.append((1,*range(2+i*n,2+(i+1)*n)))
        for j in range(i):
            for a,b in blocked:
                eqs.append((2+i*n+a,2+j*n+b,len(values)))
                values.append(True)
    return ternary(eqs,values) if chain else (eqs,values)


def board(n,edges,p):
    return Board(compile_graph(*system(n,edges,p)))


def layers(k):
    """Cartesian product of the 13-vertex graph with a path on k vertices."""
    edges = {(13*i+a,13*i+b) for i in range(k) for a,b in circular(13,(1,5))}
    return edges|{(a,a+13) for a in range(13*(k-1))}


def square_graph(diagonal=False):
    """Two copies of the 13-vertex graph as Cartesian axes, optionally coupled."""
    e = circular(13,(1,5))
    out = {(13*i+a,13*i+b) for i in range(13) for a,b in e}
    out.update((13*a+i,13*b+i) for i in range(13) for a,b in e)
    if diagonal:
        out.update(tuple(sorted((13*i+j,13*((i+2)%13)+(j+2)%13)))
                   for i in range(13) for j in range(13))
    return out
