"""Exact sampling of quadratic Fourier projections, with certified exact subcases."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import binary_kernel, bitlist
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v24 import value
from cancellation_geometry_v25 import essential
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v37_planner import BudgetExceeded, elimination_order
from cancellation_geometry_v50 import bags, Plan, verify_plan, contract
from cancellation_geometry_v51 import basis
from cancellation_geometry_v61 import Branch, restrict_weight, solve as gate_solve
from cancellation_geometry_v63 import branch as previous_branch, pull_term


@dataclass
class Projection:
    n: int
    forms: tuple
    pivots: tuple
    chart: set
    linear: list
    edges: dict

    def sample(self,x,noise):
        """Exact law for independent uniform n-bit x and k-bit noise."""
        k=len(self.forms)
        edges=[edge for edge,coefficient in self.edges.items() if value(coefficient,x)]
        y=sum(value(g,x)<<i for i,g in enumerate(self.linear))
        y^=offset(edges,k)
        for i,j in edges:
            y^=((noise>>i)&1)<<j
            y^=((noise>>j)&1)<<i
        return y


def projection(phase,weight,n):
    forms=essential(weight,(1<<n)-1)
    pivots=tuple(1<<(a.bit_length()-1) for a in forms)
    mask=sum(pivots)
    indices={p:1<<i for i,p in enumerate(pivots)}
    chart={sum(indices[b] for b in bitlist(t)) for t in weight if not t & ~mask}
    linear=[]
    edges={}
    for i,a in enumerate(forms):
        g=derivative(phase,a)
        linear.append(frozenset(t for t in g if not t & mask))
        for j,b in enumerate(forms[:i]):
            mixed=derivative(g,b)
            slope=sum(t for t in mixed if t)
            if any((slope & c).bit_count()%2 for c in forms):
                return None  # A third derivative inside W is nonzero.
            coeff=frozenset(t for t in mixed if not t & mask)
            if coeff:
                edges[j,i]=coeff
    return Projection(n,forms,pivots,chart,linear,edges)


def offset(edges,k):
    """Quadratic refinement on the radical fixes the affine support offset."""
    rows=[0]*k
    terms=[]
    for i,j in edges:
        rows[i]|=1<<j
        rows[j]|=1<<i
        terms.append((1<<i)|(1<<j))
    equations=[(r,value(terms,r)) for r in binary_kernel(rows,(1<<k)-1)]
    return affine_space(equations,k)[0]


def bipartite(edges,k):
    graph=[[] for _ in range(k)]
    for i,j in edges:
        graph[i].append(j)
        graph[j].append(i)
    color={}
    for start in range(k):
        if start in color:
            continue
        color[start]=0
        stack=[start]
        while stack:
            i=stack.pop()
            for j in graph[i]:
                if j not in color:
                    color[j]=1-color[i]
                    stack.append(j)
                elif color[j]==color[i]:
                    return False
    return True


def readout(proj,shift,equations):
    # Free physical bits select a coset. Its unused pivot bits supply fresh noise.
    y=[set(restrict_weight(g,equations)) for g in proj.linear]
    for i in range(len(y)):
        if shift>>i & 1:
            y[i].symmetric_difference_update({0})
    for (i,j),coeff in proj.edges.items():
        coeff=restrict_weight(coeff,equations)
        for target,source in ((i,j),(j,i)):
            y[target].symmetric_difference_update(t|proj.pivots[source] for t in coeff)
    out=set()
    for t in proj.chart:
        out.symmetric_difference_update(pull_term(t,y))
    return out


def charts(proj):
    """Polynomially many equally weighted cells; None requests exact fallback."""
    k=len(proj.forms)
    if bipartite(proj.edges,k):
        return [(0,())]
    slopes=basis(sum(coeff) for coeff in proj.edges.values())
    if 1<<len(slopes)>max(1,proj.n):
        return None
    cells=[]
    for word in range(1<<len(slopes)):
        x,_,eqs=affine_space([(s,(word>>j)&1) for j,s in enumerate(slopes)],proj.n)
        active=[e for e,c in proj.edges.items() if value(c,x)]
        cells.append((offset(active,k),eqs))
    return cells


@dataclass(frozen=True)
class Result(Branch):
    cells: int = 0
    table_entries: int = 0


def exact_bias(poly,n):
    live=(1<<n)-1
    if all(t.bit_count()<=2 for t in poly):
        if not poly-{0}:
            return Fraction((-1)**(0 in poly)),0,0
        return Fraction(quadratic_gap(poly,live),1<<n),1,0
    try:
        order,width=elimination_order(poly,live,max_width=6)
    except BudgetExceeded:
        return None
    sizes=bags(poly,live,order)
    plan=Plan(0,tuple(order),width,sum(1<<s.bit_count() for s in sizes))
    verify_plan(poly,live,plan,6)
    signed,_,entries=contract(poly,plan)
    return Fraction(signed,1<<n),0,entries


def branch(phase,weight,n,max_d=None,parity_reducer=None):
    proj=projection(phase,weight,n)
    cells=charts(proj) if proj is not None else None
    if cells:
        total=Fraction()
        sums=entries=0
        for shift,eqs in cells:
            result=exact_bias(readout(proj,shift,eqs),n)
            if result is None:
                break
            avg,count,work=result
            total+=avg
            sums+=count
            entries+=work
        else:
            return Result(total/len(cells),0,'quadratic cosets',sums,cells=len(cells),
                          table_entries=entries)
    return previous_branch(phase,weight,n,max_d)


def solve(circuit,output,max_d=None):
    return gate_solve(circuit,output,max_d,branch_solver=branch)


def sample_decision(circuit,output,*,draws=64,rng=None):
    """Promised yes/no decision by sampling. With 64 independent draws per
    branch the one-sided error bound is exp(-64/18) on a 1/3 vs 2/3 promise.
    A supplied RNG makes experiments reproducible. Returns label and estimate.
    """
    from random import SystemRandom
    from cancellation_geometry_v42 import Unsupported

    if draws<1:
        raise ValueError('draws must be positive')
    if rng is None:
        rng=SystemRandom()

    def sample_branch(f,h,n,cap,reducer):
        p=projection(f,h,n)
        if p is None:
            raise Unsupported('phase has a cubic interaction within the measured space')
        signed=0
        for _ in range(draws):
            y=p.sample(rng.getrandbits(n),rng.getrandbits(len(p.forms)))
            signed+=1-2*value(p.chart,y)
        return Branch(Fraction(signed,draws),0,'sampled quadratic cosets',0)

    estimate,_=gate_solve(circuit,output,branch_solver=sample_branch)
    return estimate>=Fraction(1,2),estimate
