"""Coloring controls. Names of underlying points are for the tests only."""
from itertools import combinations


def disjoint(edges):
    return len(edges),[(i,j) for i,j in combinations(range(len(edges)),2)
                       if set(edges[i]).isdisjoint(edges[j])]


def pairs(m):
    return disjoint(list(combinations(range(m),2)))


def clebsch():
    labels = [x for x in range(32) if x.bit_count()%2==0]
    return 16,[(i,j) for i,j in combinations(range(16),2)
               if (labels[i]^labels[j]).bit_count()==4]


def weighted():
    """One extra row breaks the uniform count while keeping the obstruction."""
    n,edges = pairs(7)
    return n+1,edges+[(i,n) for i in (0,2,3,4,6,7,9,10,11,12,13,15,17,19,20)]


def chain(copies,width=1):
    n,e = clebsch()
    return n*copies,[(i+n*h,j+n*h) for h in range(copies) for i,j in e]+[
        (n*h+i,n*h+n+i) for h in range(copies-1) for i in range(width)]
