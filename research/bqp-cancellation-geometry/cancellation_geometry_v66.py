"""Eliminate hidden cubic blocks whose boundary has one nonzero signed sum."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import toggle
from cancellation_geometry_v17 import compact
from cancellation_geometry_v24 import assignments, value
from cancellation_geometry_v50 import core
from cancellation_geometry_v51 import basis, center_blocks, rewrite
from cancellation_geometry_v61 import solve as gate_solve
from cancellation_geometry_v64 import exact_bias
from cancellation_geometry_v65 import Result, branch as previous_branch, doubled_phase


@dataclass(frozen=True)
class BoundaryResult(Result):
    eliminated: int = 0
    local_assignments: int = 0
    first_tables: tuple = ()
    modulo_four_blocks: int = 0


def boundary_table(poly,mask):
    """Group local signed sums by exactly the linear forms that cross the cut."""
    local=set()
    columns={}
    for t in poly:
        inside=t&mask
        if not inside:
            continue
        outside=t^inside
        if not outside:
            local.add(t)
        else:
            if inside.bit_count()!=1 or outside.bit_count()!=1:
                raise ValueError('block decomposition left a mixed term of degree above two')
            columns[outside]=columns.get(outside,0)^inside
    forms=basis(columns.values())
    totals=[0]*(1<<len(forms))
    witness=[0]*len(totals)
    for x in assignments(mask):
        label=sum(((x&f).bit_count()%2)<<i for i,f in enumerate(forms))
        totals[label]+=1-2*value(local,x)
        witness[label]=x
    return totals,witness


def complete_graph_sum(poly,blocks,tables):
    """With one boundary parity per block, each edge contributes b_i*b_j."""
    if len(tables)!=len(blocks) or any(len(t)!=2 for t in tables):
        return None
    owner={1<<i:j for j,mask in enumerate(blocks) for i in range(mask.bit_length())
           if mask>>i&1}
    edges=set()
    for t in poly:
        if t.bit_count()==2:
            a=t&-t
            i,j=owner[a],owner[t^a]
            if i!=j:
                edges.add((min(i,j),max(i,j)))
    if len(edges)!=len(blocks)*(len(blocks)-1)//2:
        return None
    counts=[1,0,0,0]
    for zero,one in tables:
        counts=[zero*counts[j]+one*counts[(j-1)%4] for j in range(4)]
    gap=counts[0]+counts[1]-counts[2]-counts[3]
    return -gap if 0 in poly else gap


def eliminate(poly,blocks,k):
    live=(1<<k)-1
    factor=1
    eliminated=work=0
    first_tables=[]
    first=True
    while blocks:
        tables=[]
        remove=[]
        representative=0
        for mask in blocks:
            if mask.bit_count()>6:
                continue
            totals,witness=boundary_table(poly,mask)
            work+=1<<mask.bit_count()
            tables.append(totals)
            if first:
                first_tables.append(tuple(totals))
            occupied=[i for i,signed in enumerate(totals) if signed]
            if not occupied:
                return Fraction(0),0,0,eliminated+1,work,tuple(first_tables),0
            if len(occupied)==1:
                label=occupied[0]
                factor*=totals[label]
                representative|=witness[label]
                remove.append(mask)
        first=False
        if not remove:
            gap=complete_graph_sum(poly,blocks,tables)
            if gap is not None:
                return (Fraction(factor*gap,1<<k),0,0,eliminated,work,
                        tuple(first_tables),len(blocks))
            break
        # Drop local terms already included in their signed sums. Evaluate
        # cross terms once, even when both incident blocks disappear together.
        fixed=sum(remove)
        reduced=set()
        for t in poly:
            if t and t & fixed and any(t&mask==t for mask in remove):
                continue
            if t & fixed & ~representative:
                continue
            toggle(reduced,t & ~fixed)
        poly=reduced
        live^=fixed
        blocks=[mask for mask in blocks if not mask & fixed]
        eliminated+=len(remove)
    if not eliminated:
        return None
    answer=exact_bias(compact(poly,live),live.bit_count())
    if answer is None:
        return None
    avg,sums,entries=answer
    return (avg*Fraction(factor,1<<(k-live.bit_count())),sums,entries,
            eliminated,work,tuple(first_tables),0)


def decompose(f,h,n):
    residual,active,scale=core(doubled_phase(f,h,n),(1<<(3*n))-1)
    if not scale or not any(t.bit_count()==3 for t in residual):
        return None
    k=active.bit_count()
    poly=compact(residual,active)
    blocks,_=center_blocks(poly,k)
    if len(blocks)<2:
        return None
    columns=[v for block in blocks for v in block]
    poly=rewrite(poly,columns)
    sizes=tuple(map(len,blocks))
    masks=[]
    start=0
    for size in sizes:
        masks.append(((1<<size)-1)<<start)
        start+=size
    return poly,masks,k,scale


def bias_bound(f,h,n):
    """Triangle-inequality cap on |E|, valid for *any* inter-block signs."""
    chart=decompose(f,h,n)
    if chart is None:
        return Fraction(1)
    poly,masks,_,scale=chart
    cap=scale
    for mask in masks:
        if mask.bit_count()>6:
            cap*=1<<mask.bit_count()
        else:
            weights,_=boundary_table(poly,mask)
            cap*=sum(map(abs,weights))
    return min(Fraction(1),Fraction(cap,1<<(2*n)))


def certificate(f,h,n):
    chart=decompose(f,h,n)
    if chart is None:
        return None
    poly,masks,k,scale=chart
    sizes=tuple(mask.bit_count() for mask in masks)
    reduced=eliminate(poly,masks,k)
    if reduced is None:
        return None
    avg,sums,entries,removed,work,tables,mod4=reduced
    avg*=Fraction(scale<<k,1<<(2*n))
    assert -1<=avg<=1
    return BoundaryResult(avg,0,'signed block boundaries',sums,residual_bits=k,
                          block_sizes=sizes,table_entries=entries,eliminated=removed,
                          local_assignments=work,first_tables=tables,modulo_four_blocks=mod4)


def branch(f,h,n,max_d=None,parity_reducer=None):
    ans=certificate(f,h,n)
    return ans if ans is not None else previous_branch(f,h,n,max_d)


def solve(circuit,output,max_d=None):
    return gate_solve(circuit,output,max_d,branch_solver=branch)
