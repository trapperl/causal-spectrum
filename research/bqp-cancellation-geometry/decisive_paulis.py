"""Gate-derived promise certificates for a signed readout. Real H/X/CX/CCX circuits.
Requires the BQP research directory's bqp_experiment_v5.py and parity_moment.py.
"""
from fractions import Fraction as F
from itertools import combinations
from math import isqrt

from bqp_experiment_v5 import normalize, anti, parity
from parity_moment import rotate, plus

GAP = F(1,3)
ID = (0,0)


def compact(circuit,output):
    gates = normalize(circuit,output,0)
    sites = sorted({output}|{q for g in gates for q in g[1:]})
    pos = {q:i for i,q in enumerate(sites)}
    return [(op,*(pos[q] for q in qs)) for op,*qs in gates],pos[output],sites


def retire(terms,fresh):
    """Take the zero-input matrix element on any wires just encountered in reverse."""
    if not fresh:
        return terms
    out = {}
    for (x,z),c in terms.items():
        if not x & fresh:
            plus(out,(x,z & ~fresh),c)
    return out


def sweep(gates,out,cap):
    """Yield the exact sign at each reached cut. Wires not yet touched are fresh."""
    seen=0
    new=[]
    for g in gates:
        touched=sum(1<<q for q in g[1:])
        new.append(touched & ~seen)
        seen |= touched
    terms=retire({(0,1<<out):F(1)},(1<<out)&~seen)
    yield len(gates),terms
    for i in range(len(gates)-1,-1,-1):
        terms=retire(rotate(terms,gates[i]),new[i])
        if len(terms)>cap:
            return
        yield i,terms


def plan(terms):
    """Return a minimum fixed set for an offset-free mutually anticommuting sign.
    None means this theorem does not apply. The input need not cover all cuts.
    """
    if ID in terms:
        return None
    words=sorted(terms,key=lambda p:(-abs(terms[p]),p))
    if any(parity(x & z) for x,z in words):
        raise ValueError('non-Hermitian real word')
    for p,q in combinations(words,2):
        if not anti(p,q):
            return None
    tail2=sum((v*v for v in terms.values()),F())
    if tail2>1:
        raise ValueError('not a sign contraction')
    used=0
    while tail2>=GAP**2:
        tail2-=terms[words[used]]**2
        used+=1
    return tuple(words[:used]),tail2


def prefix_mean(gates,cut,word,cap):
    """Exact integer-word expectation or None. Capped after each gate."""
    terms={word:F(1)}
    active_steps=0
    peak=1
    for i in range(cut-1,-1,-1):
        gate=gates[i]
        mask=sum(1<<q for q in gate[1:])
        if not any((x|z)&mask for x,z in terms):
            continue
        active_steps+=1
        terms=rotate(terms,gate)
        peak=max(peak,len(terms))
        if len(terms)>cap:
            return None
    return sum((c for (x,z),c in terms.items() if not x),F()),peak,active_steps


def root_up(q,bits=48):
    if q<0:
        raise ValueError('negative squared radius')
    n=q.numerator<<(2*bits)
    d=q.denominator
    i=isqrt(n//d)
    return F(i+int(i*i*d<n),1<<bits)


def interval(terms,answers):
    """Assumes plan verified anticommutation. Includes the promise, with no rounding
    used in deciding which side is impossible. Returned endpoints round outward.
    """
    center=sum((terms[p]*v for p,v in answers.items()),F())
    budget=1-sum((v*v for v in answers.values()),F())
    tail2=sum((v*v for p,v in terms.items() if p not in answers),F())
    rad2=budget*tail2
    radius=root_up(rad2)
    lo=max(F(),(1-center-radius)/2)
    hi=min(F(1),(1-center+radius)/2)
    no_possible = center>=GAP or (GAP-center)**2<=rad2
    yes_possible = center<=-GAP or (GAP+center)**2<=rad2
    label = ('UNRESOLVED' if yes_possible else 'NO') if no_possible else ('YES' if yes_possible else 'GAP')
    return dict(label=label,lower=lo,upper=hi,center=center,radius_squared=rad2)


def decisive(circuit,output,*,suffix_cap=4096,prefix_cap=64,allow_exact=True):
    """Search backward with no cut or masks supplied. Inputs are initialized to zero.
    Try nontrivial pruning first. An optional exact fallback uses the same caps.
    """
    gates,out,sites=compact(circuit,output)
    if min(suffix_cap,prefix_cap)<1:
        raise ValueError('positive term caps required')
    peak=0
    for fallback in ([False,True] if allow_exact else [False]):
        for cut,terms in sweep(gates,out,suffix_cap):
            peak=max(peak,len(terms))
            choice=plan(terms)
            if choice is None:
                continue
            keep,tail2=choice
            if (len(keep)==len(terms)) != fallback:
                continue
            answers={}
            maxcost=steps=0
            for word in keep:
                resp=prefix_mean(gates,cut,word,prefix_cap)
                if resp is None:
                    break
                val,cost,layers=resp
                maxcost=max(maxcost,cost)
                steps+=layers
                answers[word]=val
            else:
                result=interval(terms,answers)
                result.update(cut=cut,total=len(terms),minimum=len(keep),
                              terms=terms,answers=answers,sites=sites,tail_squared=tail2,
                              suffix_peak=peak,prefix_peak=maxcost,active_steps=steps)
                return result
    return dict(label='UNRESOLVED',lower=F(),upper=F(1),suffix_peak=peak)


def indispensable(terms):
    """Exactly those individual coefficients whose omission can change a promised
    decision with *all other Pauli means fixed*, assuming a centered sign."""
    if ID in terms:
        raise ValueError('requires a centered sign')
    return {p for p,a in terms.items() if abs(a)>=GAP}


def isolated_choice(terms):
    """Cheap sufficient rule for centered signs, even for commuting terms.
    If it succeeds, the returned singleton is necessary and sufficient."""
    needed=indispensable(terms)
    if len(needed)!=1:
        return None
    p=next(iter(needed))
    tail=sum((abs(a) for word,a in terms.items() if word!=p),F())
    if tail<GAP:
        return p,tail
    return None
