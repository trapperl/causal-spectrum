"""A family of unique generalized Sudoku boards with a degree obstruction.

All row, column and graph color indices are zero-based. Sudoku symbols are
one-based, zero denotes a blank. The large boards are defined by random access.
"""
from itertools import product
from collections import defaultdict


def torus(m):
    """Each vertex has two outgoing and two incoming edges."""
    if m < 3:
        raise ValueError('side must be at least 3')
    edges = []
    star = [[] for _ in range(m*m)]
    for v in range(m*m):
        i,j = divmod(v,m)
        for w in (i*m+(j+1)%m, ((i+1)%m)*m+j):
            e = len(edges)
            edges.append((v,w))
            star[v].append((e,1))
            star[w].append((e,-1))
    return edges,star


def system(m):
    """Return positive exact-one clauses and the unique inactive solution."""
    edges,star = torus(m)
    clauses = []
    values = [False]  # variable 0 selects active mode

    def var(value):
        values.append(value)
        return len(values)-1

    complement = [[var(True) for a in range(3)] for e in edges]
    for v,incident in enumerate(star):
        dummy = var(True)
        clauses.append([dummy,0])
        options = []
        for colors in product(range(3),repeat=4):
            if sum(a*sgn for a,(_,sgn) in zip(colors,incident))%3 == (v==0):
                options.append((colors,var(False)))
        assert len(options)==27
        clauses.append([dummy]+[x for _,x in options])
        for i,(e,_) in enumerate(incident):
            for a in range(3):
                clauses.append([complement[e][a]]+[x for p,x in options if p[i]==a])
    return clauses,values


class Graph:
    """Bipartite graph with prescribed incident palettes and one given coloring.

    A paired node has one left and one right vertex. All edges are (left,right).
    Each port is (paired node, color when true, color when false).
    """
    def __init__(self):
        self.palette = []
        self.color = {}
        self.source = []

    def node(self,*colors):
        i = len(self.palette)
        self.palette.append(tuple(colors))
        return i

    def edge(self,l,r,c):
        assert (l,r) not in self.color
        self.color[l,r] = c

    def tether(self,u,a,b,value):
        # A length-three path connecting twins, forcing its endpoints equal.
        i = self.node(a,b)
        self.edge(u,i,value)
        self.edge(i,i,a^b^value)
        self.edge(i,u,value)

    def wire(self,port,v,on,off,bit):
        u,t,f = port
        assert {t,f}=={on,off} and t!=f
        c = t if bit else f
        i = self.node(t,f)
        if t==on:
            j = self.node(t,f)
            # Two mirrored length-three paths.
            self.edge(u,i,c)
            self.edge(i,u,c)
            self.edge(j,i,t^f^c)
            self.edge(i,j,t^f^c)
            self.edge(j,v,c)
            self.edge(v,j,c)
        else:
            # Two mirrored length-two paths.
            self.edge(u,i,c)
            self.edge(i,u,c)
            self.edge(i,v,t^f^c)
            self.edge(v,i,t^f^c)

    def split(self,port,z,bit):
        _,t,f = port
        assert z not in (t,f)
        v = self.node(t,f,z)
        self.wire(port,v,t,f,bit)
        return (v,z,t),(v,f,z)

    def route(self,port,target,bit):
        v,k = target
        desired = {0,k}
        while set(port[1:])!=desired:
            z = min(desired-set(port[1:]))
            a,b = self.split(port,z,bit)
            if port[1] in desired or port[2] not in desired:
                port,spare = a,b
            else:
                port,spare = b,a
            w,t,f = spare
            self.tether(w,t,f,t if bit else f)
        self.wire(port,v,0,k,bit)

    def check(self):
        left = [set() for _ in self.palette]
        right = [set() for _ in self.palette]
        for (i,j),c in self.color.items():
            assert c not in left[i] and c not in right[j]
            left[i].add(c)
            right[j].add(c)
        for i,p in enumerate(self.palette):
            assert len(set(p))==len(p) and set(p)==left[i]==right[i]


def compile_graph(clauses,values):
    g = Graph()
    occurs = defaultdict(list)
    for clause in clauses:
        q = len(clause)
        assert q>=2 and sum(values[x] for x in clause)==1
        k = next(i for i,x in enumerate(clause,1) if values[x])
        c = g.node(*range(q+1))
        h = g.node(*range(1,q+1))
        g.edge(c,h,k)
        g.edge(h,c,k)
        for j in range(1,q):
            g.tether(h,j,j+1,j if j<k else j+1)
        for j,x in enumerate(clause,1):
            occurs[x].append((c,j))
    for x,bit in enumerate(values):
        u = g.node(0,1)
        g.edge(u,u,int(bit))
        g.source.append((u,u))
        port = (u,0,1)
        targets = occurs[x]
        assert targets
        for target in targets[:-1]:
            z = next(c for c in range(3) if c not in port[1:])
            out,port = g.split(port,z,bit)
            g.route(out,target,bit)
        g.route(port,targets[-1],bit)
    g.check()
    return g


class Board:
    """Compact specification of an ordinary square-box Sudoku, without extra rules."""
    def __init__(self,g):
        g.check()
        self.stride = 1 << max(g.color.values()).bit_length()
        self.p = p = 1 << (self.stride*len(g.palette)-1).bit_length()
        self.box = 4*p
        self.side = self.box**2
        self.holes = set()
        self.changes = {}
        for (i,j),t in g.color.items():
            r,c = p+i*self.stride,2*p+j
            self.holes.add((r,c))
            for pos,value in (((r,c),t),((r,r^t),r^c),((c^t,c),r^c),((c^t,r^t),t)):
                assert pos not in self.changes
                self.changes[pos] = value

    def latin(self,r,c):
        return self.changes.get((r,c),r^c)

    def cell(self,i,j,solved=False):
        if not 0<=i<self.side or not 0<=j<self.side:
            raise ValueError('cell outside board')
        b = self.box
        if i<b and j%b==0:
            loc = i,j//b
            if not solved and loc in self.holes:
                return 0
            return 1+b*self.latin(*loc)
        return 1+((i%b)*b+i//b+j)%self.side

    def source_cell(self,g,x=0):
        a,b = g.source[x]
        return self.p+a*self.stride,(2*self.p+b)*self.box


def example(m=13):
    clauses,values = system(m)
    g = compile_graph(clauses,values)
    board = Board(g)
    i,j = board.source_cell(g)
    assert board.cell(i,j)==0 and board.cell(i,j,True)==1
    print('m',m,'variables',len(values),'clauses',len(clauses),'vertices per side',len(g.palette))
    print('box',board.box,'side',board.side,'holes',len(board.holes))
    print('zero-based flag coordinates',i,j,'solution digit 1, active digit',board.box+1)
    return board


if __name__=='__main__':
    example()
