"""Exact bounded-Pauli-weight transport of states, observables and unknown charges."""
from fractions import Fraction
from math import prod

from bqp_experiment_v5 import bitlist, normalize
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v75 import step
from conserved_weight import and_preparation


def compact_gates(gates, sites):
    pos = {q:i for i,q in enumerate(sites)}
    return [(name, *(pos[q] for q in qs)) for name,*qs in gates]


def weight(word):
    x,z = word
    return (x|z).bit_count()


def subtract(target, source, multiple):
    for word, coefficient in source.items():
        result = target.get(word,0) - multiple*coefficient
        if result:
            target[word] = result
        else:
            target.pop(word,None)


def impose(columns, equations):
    """Each equation is a word whose coefficient must vanish in the 'image' map."""
    for word in equations:
        pivot = next((i for i,(_,image) in enumerate(columns) if word in image),None)
        if pivot is None:
            continue
        origin,image = columns.pop(pivot)
        for other,transported in columns:
            if word in transported:
                ratio = Fraction(transported[word],image[word])
                subtract(other,origin,ratio)
                subtract(transported,image,ratio)


def conserved_charges(circuit, width=2, *, wires=(), diagonal=False):
    """All traceless one-site fixed sums with a width-bounded trajectory.

    Return a rational basis in (wire, 'X'/'Y'/'Z') coordinates. Adding the
    identity always gives another conserved observable. 'wires' includes idles.
    """
    if width<1:
        raise ValueError("positive weight bound required")
    gates = normalize(circuit,0,0)
    sites = sorted(set(wires) | {q for g in gates for q in g[1:]})
    axes = {}
    for i,q in enumerate(sites):
        b = 1<<i
        axes.update({(b,0):(q,'X'),(0,b):(q,'Z'),(b,b):(q,'Y')})
    if diagonal:
        axes = {word:label for word,label in axes.items() if label[1]=='Z'}
    # Odd transpose parity represents i X^x Z^z; real conjugation preserves parity.
    columns = [({word:Fraction(1)},{word:Fraction(1)}) for word in axes]
    for gate in compact_gates(gates,sites):
        columns = [(origin,step(image,gate)) for origin,image in columns]
        excess = {word for _,image in columns for word in image if weight(word)>width}
        impose(columns,sorted(excess))
    for origin,image in columns:
        subtract(image,origin,1)
    mismatch = {word for _,image in columns for word in image}
    impose(columns,sorted(mismatch))
    return [{axes[word]:c for word,c in origin.items()} for origin,_ in columns]


def charge_bound(circuit, output=0, initial=0, *, width=2):
    """Bound an output using discovered diagonal charges after a product H prefix."""
    gates = normalize(circuit,output,initial)
    sites = sorted({output,*(q for g in gates for q in g[1:])})
    fair = set()
    cut = 0
    while cut<len(gates) and gates[cut][0]=='H':
        fair.symmetric_difference_update([gates[cut][1]])
        cut += 1
    charges = conserved_charges(gates[cut:],width,wires=sites,diagonal=True)
    lo,hi = Fraction(0),Fraction(1)
    for charge in charges:
        measured = charge.get((output,'Z'),0)
        if not measured:
            continue
        mean = sum(c*(-1 if (initial>>q)&1 else 1) for (q,_),c in charge.items() if q not in fair)
        radius = sum(abs(c) for (q,_),c in charge.items() if q!=output)
        zlo,zhi = sorted(((mean-radius)/measured,(mean+radius)/measured))
        lo,hi = max(lo,(1-zhi)/2),min(hi,(1-zlo)/2)
    return Certificate("conserved diagonal expectations",lo,hi,cut=cut)


def product_axes(charge, mask):
    """Recognize a sum of unit real single-site Pauli axes on the complete register."""
    axes = {}
    for (x,z),coef in charge.items():
        b = x|z
        if b.bit_count()!=1 or x==z:
            return None
        pair = axes.setdefault(b,[0,0])
        pair[int(bool(z))] = coef
    if sum(axes)!=mask or any(a*a+b*b!=1 for a,b in axes.values()):
        return None
    return axes


def product_sign(observable, axes, polarization):
    mean = Fraction(0)
    for (x,z),coef in observable.items():
        if x&z:
            continue  # All local Y means vanish for these real product states.
        moment = prod(polarization*axes[b][0] for b in bitlist(x))
        moment *= prod(polarization*axes[b][1] for b in bitlist(z))
        mean += coef*moment
    return mean


def join(gates, charge, polarization, out, width, offset, method):
    """Try all simultaneous cuts for a single input representation."""
    mask = sum(z for x,z in charge)
    cuts = {}
    for i in range(len(gates)+1):
        axes = product_axes(charge,mask)
        if axes is not None:
            cuts[i] = axes
        if i==len(gates):
            break
        charge = step(charge,gates[i])
        if any(weight(word)>width for word in charge):
            break
    observable = {(0,1<<out):Fraction(1)}
    for i in range(len(gates),-1,-1):
        if i in cuts:
            mean = product_sign(observable,cuts[i],polarization)
            p = (1-mean)/2
            return Certificate(method,p,p,cut=offset+i)
        if i==0:
            break
        observable = step(observable,gates[i-1])
        if any(weight(word)>width for word in observable):
            break
    raise Unsupported("no exact product-state meeting cut at this weight")


def solve(circuit, output=0, initial=0, *, width=3):
    """Return the exact output probability when either starting representation joins."""
    if width<1:
        raise ValueError("positive weight bound required")
    gates = normalize(circuit,output,initial)
    sites = sorted({output,*(q for gate in gates for q in gate[1:])})
    gates = compact_gates(gates,sites)
    out = sites.index(output)
    if not initial:
        try:
            data,cut = and_preparation(gates)
            suffix = gates[cut:]
            if out in data and all(data.issuperset(g[1:]) for g in suffix):
                charge = {(0,1<<q):Fraction(1) for q in data}
                return join(suffix,charge,Fraction(1,2),out,width,cut,"reduced product charge")
        except Unsupported:
            pass
    charge = {(0,1<<i):Fraction(-1 if (initial>>q)&1 else 1) for i,q in enumerate(sites)}
    return join(gates,charge,Fraction(1),out,width,0,"pure product charge")
