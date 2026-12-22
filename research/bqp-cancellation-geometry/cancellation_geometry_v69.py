"""Symbolic output sign propagation and a one-sided decision certificate."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import cancel_involutions, cone, normalize, phase_gates, toggle
from cancellation_geometry_v16 import derivative, quadratic_gap


@dataclass(frozen=True)
class Certificate:
    method: str
    lower: Fraction
    upper: Fraction
    cut: int | None = None
    wire: int | None = None
    value: int | None = None

    @property
    def label(self):
        if self.upper<Fraction(2,3) and self.lower>Fraction(1,3):
            return 'GAP'
        if self.upper<Fraction(2,3):
            return 'NO'
        if self.lower>Fraction(1,3):
            return 'YES'
        return 'UNRESOLVED'


def symbolic(gates,output,initial):
    """Pull back X^a D_P, with P quadratic, until the product-state prefix."""
    compiled=phase_gates(gates)
    free=0
    cut=0
    while cut<len(compiled) and compiled[cut][0]=='H':
        free^=1<<compiled[cut][1]
        cut+=1
    shift=0
    phase={1<<output}
    for name,*qs in reversed(compiled[cut:]):
        if name!='H':
            monomial=sum(1<<q for q in qs)
            phase.symmetric_difference_update(derivative({monomial},shift))
            continue
        bit=1<<qs[0]
        if any(t & bit and t!=bit for t in phase):
            return None
        z=bit in phase
        x=bool(shift & bit)
        if x!=z:
            shift^=bit
            toggle(phase,bit)
        if x and z:
            toggle(phase,0)
    if shift & ~free:
        expectation=Fraction(0)
    else:
        restricted=set()
        for term in phase:
            if not term & ~free & ~initial:
                toggle(restricted,term & free)
        sign=(-1)**((shift & initial).bit_count()%2)
        expectation=Fraction(sign*quadratic_gap(restricted,free),1<<free.bit_count())
    p=(1-expectation)/2
    return Certificate('symbolic observable',p,p)


def update(known,gate):
    """Sound basis constants for a possibly entangled state; missing means unknown."""
    name,*qs=gate
    target=qs[-1]
    if name=='H':
        known.pop(target,None)
        return
    if any(known.get(q)==0 for q in qs[:-1]):
        return
    if any(q not in known for q in qs[:-1]):
        known.pop(target,None)
    elif target in known:
        known[target]^=1


def sector_bound(gates,output,initial):
    """Search a cut for a control value that forces the measured outcome.

    Determine suffix forcing before asking for a prefix probability. A branch
    need not remain distinguishable after the suffix.
    """
    wires={output}|{q for g in gates for q in g[1:]}
    known={q:(initial>>q)&1 for q in wires}
    for i,g in enumerate(gates):
        for q in g[1:-1]:
            if q in known:
                continue
            for v in (0,1):
                conditional=dict(known)
                conditional[q]=v
                for suffix_gate in gates[i:]:
                    update(conditional,suffix_gate)
                if output not in conditional:
                    continue
                prefix=symbolic(cone(gates[:i],q),q,initial)
                if prefix is None:
                    continue
                mass=prefix.lower if v else 1-prefix.lower
                if mass<=Fraction(1,3):
                    continue
                forced=conditional[output]
                lo,hi=(mass,Fraction(1)) if forced else (Fraction(0),1-mass)
                return Certificate('forced sector',lo,hi,i,q,v)
        update(known,g)
    return None


def solve(circuit,output=0,initial=0):
    gates=cone(cancel_involutions(normalize(circuit,output,initial)),output)
    return (symbolic(gates,output,initial) or sector_bound(gates,output,initial)
            or Certificate('unresolved',Fraction(0),Fraction(1)))
