"""Reduce a diagonal readout on exact independent prefix components."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import cone, independent_prefixes, normalize, substitute
from cancellation_geometry_v9 import value
from cancellation_geometry_v69 import Certificate
from quadratic_sector import decide as frozen_decide
from transported_charge import compact_gates


@dataclass
class Reduction:
    gates: list
    output: int
    initial: int
    scale: Fraction  # Original output sign equals this times the residual output sign.

    def interval(self, lower, upper):
        return tuple(sorted((1-self.scale*(1-2*p))/2 for p in (lower,upper)))


def classical_cuts(gates, output, degree):
    poly = frozenset({1<<output})
    yield len(gates),poly
    for i in reversed(range(len(gates))):
        name,*sites = gates[i]
        target = 1<<sites[-1]
        if name=='H':
            if any(term & target for term in poly):
                break
        else:
            controls = sum(1<<q for q in sites[:-1])
            poly = substitute(poly,target,{target,controls})
            if any(term.bit_count()>degree for term in poly):
                break
        yield i,poly


def simplify(circuit, output=0, initial=0, *, cap=4, degree=3):
    """Search for a smaller single-output circuit or an exact constant expectation."""
    if cap<1 or degree<1:
        raise ValueError("positive component and degree bounds required")
    gates = normalize(circuit,output,initial)
    sites = sorted({output,*(q for g in gates for q in g[1:])})
    gates = compact_gates(gates,sites)
    out = sites.index(output)
    bits = sum(((initial>>q)&1)<<i for i,q in enumerate(sites))
    history = independent_prefixes(gates,out,bits,cap)
    best = Reduction(gates,out,bits,Fraction(1))
    for cut,poly in classical_cuts(gates,out,degree):
        scale = Fraction(-1 if 0 in poly else 1)
        remaining = set(poly)-{0}
        for block in history[cut]:
            touched = {m for m in remaining if m & block.mask}
            if not touched or any(m & ~block.mask for m in touched):
                continue
            bias = sum(amp*amp*(1-2*value(touched,x)) for x,amp in block.state.items())
            scale *= Fraction(bias,block.norm)
            remaining -= touched
        if not scale or not remaining:
            return Reduction([],0,0,scale)
        if len(remaining)==1:
            term, = remaining
            if term.bit_count()==1:
                next_out = term.bit_length()-1
                prefix = cone(gates[:cut],next_out)
                if len(prefix)<len(best.gates):
                    best = Reduction(prefix,next_out,bits,scale)
    return best


def decide(circuit, output=0, initial=0, *, cap=4, degree=3, width=3, moment_budget=None):
    """Repeat shortening reductions, then call the frozen solver on the residual."""
    gates = list(circuit)
    scale = Fraction(1)
    while gates:
        reduced = simplify(gates,output,initial,cap=cap,degree=degree)
        scale *= reduced.scale
        old_length = len(gates)
        gates,output,initial = reduced.gates,reduced.output,reduced.initial
        if len(gates)==old_length:
            break
    residual = frozen_decide(gates,output,initial,width=width,moment_budget=moment_budget)
    lo,hi = Reduction(gates,output,initial,scale).interval(residual.lower,residual.upper)
    return Certificate("support reduction / "+residual.method,lo,hi)
