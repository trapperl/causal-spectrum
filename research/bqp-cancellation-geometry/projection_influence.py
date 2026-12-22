"""One-sided probability bounds from joint projections, without enumerating masks.

Requires bqp_experiment_v5.py for validation only. Decisions assume a promised
parent. All comparisons with the promise thresholds use rational arithmetic.
"""
from fractions import Fraction as F
from bqp_experiment_v5 import normalize


def extract(circuit, output):
    """Peel a final linear parity, then recognize private fair masks on its bits."""
    gates = normalize(circuit, output, 0)
    wires = sorted({output} | {q for g in gates for q in g[1:]})
    pos = {q:i for i,q in enumerate(wires)}
    gs = [(g[0],*(pos[q] for q in g[1:])) for g in gates]
    parity = {pos[output]}
    flip = 0
    while gs and gs[-1][0] in ('X','CX'):
        g = gs.pop()
        if g[-1] in parity:
            if g[0]=='X':
                flip ^= 1
            else:
                parity.symmetric_difference_update([g[1]])
    uses = {}
    for i,g in enumerate(gs):
        for q in g[1:]:
            uses.setdefault(q,[]).append(i)
    masks = set()
    stream = []
    for i,g in enumerate(gs):
        op,*controls,t = g
        if any(q in parity for q in controls):
            return None
        if t not in parity:
            stream.append(g)
            continue
        if op=='X':
            flip ^= 1
            continue
        if op!='CCX':
            return None
        private = next((q for q in controls if len(uses[q])==2
                        and uses[q][1]==i and gs[uses[q][0]]==('H',q)),None)
        if private is None:
            return None
        masks.add(private)
        stream.append(('TEST',next(q for q in controls if q!=private),t))
    stream = [g for g in stream if not (g[0]=='H' and g[1] in masks)]
    return stream, flip, len(wires)


def insert(space, p):
    """Echelon insertion for interleaved binary X,Z coordinates."""
    while p:
        j = p.bit_length()-1
        if j not in space:
            space[j] = p
            break
        p ^= space[j]


def restrict(space, mask):
    """Intersect a space with the equation that one masked coordinate is zero."""
    v = next((p for p in space.values() if p & mask),0)
    if not v:
        return space
    out = {}
    for p in space.values():
        insert(out,p ^ v if p & mask else p)
    return out


def advance(outer, inner, g):
    """Transport the support bound and certified Pauli constraints together."""
    op,*qs = g
    if op=='X':
        return outer,inner
    a = 1 << (2*qs[0])
    if op=='CCX':
        b,t = (1 << (2*q) for q in qs[1:])
        sensitive = a | b | (t<<1)
        if any(p & sensitive for p in outer.values()):
            for h in (a<<1,b<<1,t):
                insert(outer,h)
            for h in (a,b,t<<1):
                inner = restrict(inner,h)
        return outer,inner
    if op=='CX':
        t = 1 << (2*qs[1])
    def move(space):
        out = {}
        for p in space.values():
            if op=='H':
                if (p & (a*3)).bit_count()==1:
                    p ^= a*3
            else:
                p ^= (t if p & a else 0) | (a<<1 if p & (t<<1) else 0)
            insert(out,p)
        return out
    return move(outer),move(inner)


def groups(stream):
    """Greedy commuting blocks and certified incompatible boundaries."""
    outer,inner = {},{}
    starts, forced = [], []
    count = peak = 0
    for g in stream:
        if g[0]!='TEST':
            if outer:
                outer,inner = advance(outer,inner,g)
        else:
            x = 1 << (2*g[1])
            if any(p & x for p in outer.values()):
                if any(p & x for p in inner.values()):
                    forced.append(count)
                starts.append(count)
                outer,inner = {},{}
            elif not starts:
                starts.append(0)
            insert(outer,x<<1)
            insert(inner,x<<1)
            count += 1
        peak = max(peak,len(outer))
    return count,starts,forced,peak


def sign_interval(k,h):
    """Conservative bounds on the unflipped sign. h counts forced turns."""
    if k==0:
        return F(1),F(1)
    if h>=4:
        return -F(1,4),F(1,4)
    upper = F(1,1 << (h//2)) * (F(707107,10**6) if h%2 else 1)
    if k<=3:
        lower = (F(1),F(0),-F(1,8),-F(1,4))[k]
    else:
        # Negative overlap requires total turning angle >= pi. After h
        # forced angles of pi/4, split the remaining angle equally.
        r = k+1-h
        angle = F(314159,100000)*F(4-h,4*r)
        cap = upper * (1-angle**2/2+angle**4/24)**r
        lower = F((-10**6 * cap.numerator)//cap.denominator,10**6)
    return lower,upper


def decide(circuit,output=0):
    """Return rigorous endpoints even on unpromised inputs. GAP excludes both."""
    read = extract(circuit,output)
    if read is None:
        return dict(label='UNRESOLVED',lower=F(0),upper=F(1),recognized=False)
    stream,flip,n = read
    count,starts,forced,peak = groups(stream)
    a,b = sign_interval(len(starts),len(forced))
    targets = {g[2] for g in stream if g[0]=='TEST'}
    if len(targets)>1:
        # Different accumulators split projections between the two sides
        # of an overlap. Bound every mixed ordering without listing them.
        k = len(starts)
        mixed_lo,_ = sign_interval(min(count,2*k-1),0)
        taps = [i for i,g in enumerate(stream) if g[0]=='TEST']
        if not any(g[0]=='CCX' for g in stream[taps[0]:taps[-1]]):
            # In ANY ordering all greedy block boundaries force a turn.
            mixed_lo = max(mixed_lo, sign_interval(4,3)[0])
        together = F(1,1 << (len(targets)-1))
        a = together*a+(1-together)*mixed_lo
        b = together*b+(1-together)
    if flip:
        a,b = -b,-a
    lo,hi = (1-b)/2,(1-a)/2
    no,yes = lo<=F(1,3),hi>=F(2,3)
    label = ('UNRESOLVED' if yes else 'NO') if no else ('YES' if yes else 'GAP')
    return dict(label=label,lower=lo,upper=hi,recognized=True,tests=count,
                starts=starts,forced=forced,peak=peak,flip=flip,wires=n,targets=len(targets))
