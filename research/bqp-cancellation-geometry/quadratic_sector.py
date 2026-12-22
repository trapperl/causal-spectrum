"""Sharp bounds for a quadratic readout on a certified stabilizer subspace."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import BudgetExceeded, bitlist, normalize, prefix_symmetries, toggle
from cancellation_geometry_v9 import mul
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v75 import prefix_mean
from shared_guard_forms import polar, spectrum
from cancellation_geometry_v42 import Unsupported
from transported_charge import charge_bound, compact_gates, solve as charge_join


def chart(equations):
    """Substitutions for pivot bits in reduced binary affine equations."""
    substitutions = {}
    for row, rhs in equations:
        pivot = 1 << (row.bit_length()-1)
        expr = set(bitlist(row ^ pivot))
        if rhs:
            expr.add(0)
        substitutions[pivot] = expr
    return substitutions


def pull(poly, substitutions):
    result = set()
    for term in poly:
        factors = list(bitlist(term))
        if not factors:
            toggle(result, 0)
        elif len(factors)==1:
            result ^= substitutions.get(term, {term})
        else:
            a,b = factors
            result ^= mul(substitutions.get(a,{a}), substitutions.get(b,{b}))
    return result


@dataclass
class Sector:
    # On the permitted support, the orbit sign is 2^-pairs times the
    # residual sign when all equations hold, and zero otherwise.
    pairs: int
    equations: tuple
    residual: set
    empty: bool = False

    def bounds(self):
        if self.empty:
            return Fraction(1,2), Fraction(1,2)
        signs = {-1,1} if self.residual-{0} else {(-1)**(0 in self.residual)}
        if self.equations:
            signs.add(0)
        magnitude = Fraction(1, 1 << self.pairs)
        return (1-max(signs)*magnitude)/2, (1-min(signs)*magnitude)/2

    def moment_count(self):
        if self.empty:
            return 0
        active = 0
        for term in self.residual:
            active |= term
        return 1 << (len(self.equations)+len(polar(self.residual,active)))

    def probability(self, moment, budget):
        """Optional exact handoff to certified prefix parity moments."""
        if self.empty:
            return Fraction(1,2)
        k = len(self.equations)
        if self.moment_count() > budget:
            raise BudgetExceeded("sector Fourier expansion exceeds moment budget")
        chars = [(0,1)]
        for mask,rhs in self.equations:
            chars += [(a^mask, sign*(-1)**rhs) for a,sign in chars]
        total = Fraction(0)
        for freq,coef in spectrum(self.residual):
            for mask,sign in chars:
                combined = freq^mask
                total += coef*sign*(moment(combined) if combined else 1)
        return (1-total/(1 << (k+self.pairs)))/2


def reduce_sector(poly, stabilizers, n):
    """Input basis is the signed echelon form returned by prefix_symmetries."""
    support = []
    shifts = []
    for _,(x,z,sign) in stabilizers:
        if x:
            shifts.append(x)  # The packed echelon key gives each nonzero X mask its own pivot.
        else:
            support.append((z,int(sign<0)))
    space = affine_space(support,n)
    assert space is not None  # A valid signed stabilizer code is nonempty.
    substitutions = chart(space[2])
    for j,shift in enumerate(shifts):
        for bit in bitlist(shift):
            substitutions.setdefault(bit,{bit}).add(1 << (n+j))
    # Substitute cut bits v, satisfying support, plus independent uniform shifts u.
    expanded = pull(poly,substitutions)
    free = ((1 << len(shifts))-1) << n
    pairs = 0
    while True:
        edge = next((t for t in expanded if (t & free).bit_count()==2),None)
        if edge is None:
            break
        a,b = bitlist(edge)
        # Average (-1)^(ab+aL+bR) over a,b: the result is (-1)^(LR)/2.
        expanded.remove(edge)
        left = {t^a for t in expanded if t&a}
        right = {t^b for t in expanded if t&b}
        expanded = {t for t in expanded if not t&edge} ^ mul(left,right)
        free ^= edge
        pairs += 1
    # Each remaining fair bit kills the sign unless its affine slope is zero.
    slopes = []
    for b in bitlist(free):
        terms = [t^b for t in expanded if t&b]
        slopes.append((sum(terms),int(0 in terms)))
    surviving = affine_space(slopes,n)
    if surviving is None:
        return Sector(pairs,(),set(),True)
    eqs = tuple(surviving[2])
    remainder = pull({t for t in expanded if not t&free},chart(eqs))
    return Sector(pairs,eqs,remainder)


def quadratic_cuts(gates, output):
    """Exact backward computational-basis sign, stopping at the first unsupported gate."""
    poly = {1 << output}
    yield len(gates),poly
    for i in reversed(range(len(gates))):
        name,*qs = gates[i]
        target = 1 << qs[-1]
        if name=='H':
            if any(t&target for t in poly):
                return
        else:
            controls = sum(1 << q for q in qs[:-1])
            poly = poly.copy()
            # Products can coincide under Boolean idempotence; XOR every occurrence.
            for term in [t for t in poly if t&target]:
                toggle(poly,(term^target)|controls)
            if any(t.bit_count()>2 for t in poly):
                return
        yield i,poly


def solve(circuit, output=0, initial=0, *, moment_budget=None, prefer_exact=False):
    """Discover all eligible cuts. Return a certificate under the usual decision promise."""
    gates = normalize(circuit,output,initial)
    sites = sorted({output,*(q for g in gates for q in g[1:])})
    gates = compact_gates(gates,sites)
    output = sites.index(output)
    initial = sum(((initial>>q)&1)<<i for i,q in enumerate(sites))
    if moment_budget is None:
        moment_budget = len(gates)+1
    if moment_budget<0:
        raise ValueError("negative moment budget")
    history,n,_ = prefix_symmetries(gates,output,initial)
    lo,hi = Fraction(0),Fraction(1)
    best = Certificate("no informative sector",lo,hi)
    candidates = []
    for cut,poly in reversed(list(quadratic_cuts(gates,output))):
        sector = reduce_sector(poly,history[cut],n)
        a,b = sector.bounds()
        if a>lo or b<hi:
            lo,hi = max(lo,a),min(hi,b)
            best = Certificate("quadratic sector range",lo,hi,cut=cut)
        if lo==hi or (best.label!="UNRESOLVED" and not prefer_exact):
            return best
        if moment_budget:
            count = sector.moment_count()
            if count<=moment_budget:
                candidates.append((count,cut,sector))
    for _,cut,sector in sorted(candidates,key=lambda c:(c[0],c[1])):
        try:
            p = sector.probability(lambda mask:prefix_mean(gates[:cut],mask,initial),
                                   moment_budget)
        except BudgetExceeded:
            continue
        assert lo<=p<=hi
        return Certificate("quadratic sector parity moments",p,p,cut=cut)
    return best


def decide(circuit, output=0, initial=0, *, width=3, moment_budget=None):
    """Try the symmetry bounds and parity handoff before expanding Pauli operators."""
    gates = list(circuit)
    sector = solve(gates,output,initial,moment_budget=moment_budget)
    if sector.label!="UNRESOLVED":
        return sector
    try:
        exact = charge_join(gates,output,initial,width=width)
    except Unsupported:
        other = charge_bound(gates,output,initial,width=width)
        return Certificate("sector and charge bounds",max(sector.lower,other.lower),
                           min(sector.upper,other.upper))
    assert sector.lower<=exact.lower<=sector.upper
    return exact
