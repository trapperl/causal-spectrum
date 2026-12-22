"""Guarded placements on disjoint five-cycles. Only the generator knows the labels."""
from .capacity import ternary
from .unique_family import compile_graph, Board


def instance(cycles,demands,chain=True):
    n = 5*cycles
    values = [False,True]+[False]*(n*demands)
    eqs = [(0,1)]
    for i in range(demands):
        eqs.append((1,*range(2+i*n,2+(i+1)*n)))
        for j in range(i):
            for a in range(n):
                for delta in (-1,0,1):
                    b = a//5*5+(a+delta)%5
                    eqs.append((2+i*n+a,2+j*n+b,len(values)))
                    values.append(True)
    return ternary(eqs,values) if chain else (eqs,values)


def puzzle(cycles,demands,chain=True):
    return Board(compile_graph(*instance(cycles,demands,chain)))
