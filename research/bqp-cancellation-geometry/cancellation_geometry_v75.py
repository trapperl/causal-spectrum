"""Certify output from one or two computational-basis parity constraints at a cut."""
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
import sys

from bqp_experiment_v5 import (
    BudgetExceeded, echelon, global_bits, local_bits, local_rotation, normalize,
    parity, pauli, quotient_word,
)
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v73 import projected_mass
from cancellation_geometry_v74 import decide as baseline

ZERO, ONE = Fraction(0), Fraction(1)
TERM_CAP = 96
MOMENT_CAP = 24


@lru_cache(maxsize=4096)
def expanded(name, qs, x, z):
    k, terms = local_rotation(name, local_bits(x,qs), local_bits(z,qs),len(qs))
    return [(global_bits(a,qs),global_bits(b,qs),Fraction(c,1<<k)) for a,b,c in terms]


def step(terms, gate):
    name, *wires = gate
    qs = tuple(wires)
    mask = sum(1 << q for q in qs)
    acc = defaultdict(Fraction)
    for (x,z), coeff in terms.items():
        for a,b,c in expanded(name,qs,x&mask,z&mask):
            acc[(x & ~mask) | a,(z & ~mask) | b] += coeff*c
    return {key:c for key,c in acc.items() if c}


def checkpoints(gates, output):
    first = max(1, (len(gates)+3)//4)
    last = min(len(gates)-1, 3*len(gates)//4)
    terms = {(0,1<<output):ONE}
    found = {}
    for i in range(len(gates)-1,first-1,-1):
        terms = step(terms,gates[i])
        if len(terms)>TERM_CAP:
            break
        # Ignore cuts whose suffix only preserves or flips the final readout.
        if i <= last and set(terms) != {(0,1<<output)}:
            found[tuple(sorted(terms.items()))] = (i,terms)
    return sorted(found.values(),key=lambda pair:(len(pair[1]),pair[0]))[:3]


def masks_for(terms):
    scores = Counter()
    strongest = sorted(terms,key=lambda k:(-abs(terms[k]),k))[:12]
    for x,z in strongest:
        if not x and z:
            scores[z] += 2*abs(terms[x,z])
        # Single-wire checks can remove off-diagonal displacement.
        for q in range(x.bit_length()):
            if (x >> q) & 1:
                scores[1<<q] += abs(terms[x,z])
    for (x,z),(u,v) in combinations(strongest,2):
        if x == u and z != v:
            scores[z^v] += min(abs(terms[x,z]),abs(terms[u,v]))
    return sorted(scores,key=lambda mask:(-scores[mask],mask))[:4]


def prefix_mean(prefix, mask, initial):
    qs = [q for q in range(mask.bit_length()) if (mask>>q)&1]
    target = qs[-1]
    readout = [('CX',q,target) for q in qs[:-1]]
    p,_ = pauli(prefix+readout,target,initial,max_terms=384)
    return 1-2*p


def block_range(terms, checks, bits):
    rows = [(0,s,-1 if bits>>j&1 else 1) for j,s in enumerate(checks)]
    n = max([s.bit_length() for s in checks]+[(x|z).bit_length() for x,z in terms])
    basis = echelon(rows,n)
    merged = defaultdict(Fraction)
    for (x,z),c in terms.items():
        reduced = quotient_word(x,z,basis,n)
        if reduced is not None:
            a,b,sign = reduced
            merged[a,b] += c*sign
    center = merged.pop((0,0),ZERO)
    radius = sum(map(abs,merged.values()),ZERO)
    # Terms bound the compressed Z observable on all coherent vectors in this sector.
    return max(ZERO,(1-center-radius)/2), min(ONE,(1-center+radius)/2)


def sectors(terms, checks, means):
    commuting = all(not parity(x&s) for x,z in terms for s in checks)
    lo,hi = (ZERO,ZERO) if commuting else (ZERO,ONE)
    details = []
    for bits in range(1<<len(checks)):
        numerator = ONE
        for j in range(1,1<<len(checks)):
            mask = 0
            for i,s in enumerate(checks):
                if j>>i&1:
                    mask ^= s
            numerator += (-1 if parity(j&bits) else 1)*means[mask]
        mass = numerator/(1<<len(checks))
        assert 0 <= mass <= 1
        low,high = block_range(terms,checks,bits)
        if commuting:
            lo += mass*low
            hi += mass*high
        else:
            lo = max(lo,projected_mass(mass,low))
            hi = min(hi,1-projected_mass(mass,1-high))
        details.append((mass,low,high))
    return lo,hi,commuting,details


def probe(gates,output,initial,*,max_checks=2,evidence=None):
    lo,hi = ZERO,ONE
    moments = {}
    stages = checkpoints(gates,output)
    for k in range(1,max_checks+1):
        for cut,terms in stages:
            masks = masks_for(terms)
            for checks in combinations(masks,k):
                needed = list(checks)
                if k == 2:
                    needed.append(checks[0]^checks[1])
                for s in needed:
                    key = (cut,s)
                    if key not in moments and len(moments)<MOMENT_CAP:
                        try:
                            moments[key] = prefix_mean(gates[:cut],s,initial)
                        except BudgetExceeded:
                            moments[key] = None
                if any(moments.get((cut,s)) is None for s in needed):
                    continue
                a,b,commuting,detail = sectors(terms,checks,{s:moments[cut,s] for s in needed})
                lo,hi = max(lo,a),min(hi,b)
                assert lo <= hi
                name = f'{k} parity / '+('commuting' if commuting else 'coherent bound')
                result = Certificate(name,lo,hi,cut=cut)
                if result.label != 'UNRESOLVED':
                    if evidence is not None:
                        evidence.update(cut=cut,masks=checks,terms=len(terms),
                                        moments=len(moments),sectors=detail,commuting=commuting,
                                        last_interval=(a,b))
                    return result
    return Certificate('parity inconclusive',lo,hi)


def decide(circuit,output=0,initial=0):
    gates = normalize(circuit,output,initial)
    bound = probe(gates,output,initial)
    if bound.label != 'UNRESOLVED':
        return bound
    other = baseline(gates,output,initial)
    return Certificate(other.method,max(bound.lower,other.lower),min(bound.upper,other.upper))


if __name__ == '__main__':
    problem = json.load(sys.stdin)
    result = decide(problem['gates'],problem.get('output',0),problem.get('initial',0))
    print(json.dumps(dict(label=result.label,**asdict(result)),default=str))
