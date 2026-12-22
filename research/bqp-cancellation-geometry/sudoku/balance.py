"""Discover and check incompatible bounds on a sum of Boolean literals."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from fractions import Fraction
from heapq import heapify,heappop,heappush
from .arithmetic import propagate,Inconsistent
from .thirds import groups


@dataclass(frozen=True)
class View:
    group: int
    links: tuple
    terms: frozenset
    patterns: tuple


def canonical(equations):
    """Use only simple signed groups for discovery. Keep originals for propagation."""
    return sorted({tuple(sorted(g)) for g in equations
                   if len(g)>3 and len({abs(x) for x in g})==len(g)})


def read_view(rows,i,links):
    """If P has one winner, each link (subset of P) + z reads the bit 1-z."""
    p = set(rows[i])
    columns = {}
    for j in links:
        q = set(rows[j])
        if len(q-p)!=1 or len(q&p)<2 or len(q&p)==len(p):
            return None
        key = -next(iter(q-p))
        if abs(key) in columns:
            return None
        columns[abs(key)] = (key,q&p)
    if not columns:
        return None
    terms = frozenset(x for x,s in columns.values())
    patterns = tuple(frozenset(x for x,s in columns.values() if a in s) for a in rows[i])
    return View(i,tuple(links),terms,patterns)


def discover(rows):
    out = {}
    hits = defaultdict(list)
    for j,q in enumerate(rows):
        for x in q:
            hits[x].append(j)
    for i,p in enumerate(rows):
        counts = Counter(j for x in p for j in hits[x])
        links = sorted(j for j,c in counts.items() if 2<=c<len(p) and c+1==len(rows[j]))
        v = read_view(rows,i,links)
        if v:
            out[i] = v
    return out


def propose(views):
    """Lower bounds from disjoint neighbors of each seed. Upper bounds from a cover."""
    by_term = defaultdict(list)
    caps = {}
    for i,v in views.items():
        caps[i] = max(map(len,v.patterns))
        for x in v.terms:
            by_term[x].append((min(len(p)-1 for p in v.patterns if x in p),i))
    for x in sorted(by_term):
        required = {x}
        lower = []
        lo = 1
        for gain,i in sorted(by_term[x],reverse=True):
            others = views[i].terms-{x}
            if gain and not others&required:
                lower.append(i)
                required.update(others)
                lo += gain
        if lo==1:
            continue
        left = set(required)
        upper = []
        hi = 0
        # A cover's cost per newly covered term can only increase.
        # Reprice a stale entry only when it reaches the front.
        heap = [(Fraction(caps[i],k),-k,i) for i,v in views.items()
                if (k:=len(left&v.terms))>caps[i]]
        heapify(heap)
        while heap:
            _,neg_size,i = heappop(heap)
            size = len(left&views[i].terms)
            if size<=caps[i]:
                continue
            if size!=-neg_size:
                heappush(heap,(Fraction(caps[i],size),-size,i))
                continue
            upper.append(i)
            left -= views[i].terms
            hi += caps[i]
        hi += len(left)
        if lo>hi:
            yield (x,tuple(lower),tuple(upper),lo,hi)


def verify(rows,links,proof):
    """Replay using group indices only. The greedy order need not be trusted."""
    x,lower,upper,lo,hi = proof
    def unpack(i):
        if i not in links or not 0<=i<len(rows) or any(
                not 0<=j<len(rows) for j in links[i]):
            return None
        return read_view(rows,i,links[i])
    terms = {x}
    minimum = 1
    for i in lower:
        v = unpack(i)
        if v is None or x not in v.terms or (v.terms-{x})&terms:
            return False
        terms.update(v.terms)
        minimum += min(len(p)-1 for p in v.patterns if x in p)
    maximum = 0
    for i in upper:
        v = unpack(i)
        if v is None:
            return False
        maximum += max(map(len,v.patterns))
        terms -= v.terms
    maximum += len(terms)
    return minimum==lo and maximum==hi and minimum>maximum


def deductions(equations):
    rows = canonical(equations)
    views = discover(rows)
    links = {i:v.links for i,v in views.items()}
    proofs = list(propose(views))
    fixed = {}
    for proof in proofs:
        if not verify(rows,links,proof):
            raise ArithmeticError('invalid counting proof')
        x = proof[0]
        if fixed.setdefault(abs(x),int(x<0))!=int(x<0):
            raise Inconsistent('both signs excluded')
    return fixed,links,proofs


def strip(holes,rows,cols,*,deduce=deductions):
    signs,starts = groups(holes,rows,cols)
    eqs = [tuple(signs.find(x) for x in row) for row in signs.long]
    fixed,links,proofs = deduce(eqs)
    propagate(eqs,fixed)
    answer = {}
    for (r,c),start in starts.items():
        for k,digit in enumerate(sorted(rows[r]&cols[c]),start):
            value = signs.find(k)
            if fixed.get(abs(value))==int(value>0):
                if (r,c) in answer:
                    raise Inconsistent('two digits in one cell')
                answer[r,c] = digit
    return answer,links,proofs


def reduce_events(live,units,allowed,*,deduce=deductions):
    """Ordinary-grid pass. Derive signed groups after closing the live pairs."""
    from .thirds import Signs
    from .partners import filter_pairs
    from .sudoku import bitlist
    stats = Counter()
    while live:
        live,allowed = filter_pairs(live,units,{x:allowed[x]&live for x in bitlist(live)})
        if not live or all((g&live).bit_count()==1 for g in units):
            break
        signs = Signs()
        ids = {x:i for i,x in enumerate(bitlist(live),1)}
        signs.link.extend(range(1,len(ids)+1))
        for g in units:
            signs.group(tuple(ids[x] for x in bitlist(g&live)))
        eqs = [tuple(signs.find(x) for x in row) for row in signs.long]
        try:
            fixed,links,proofs = deduce(eqs)
            stats['passes'] += 1
            stats['views'] += len(links)
            stats['proofs'] += len(proofs)
            if not proofs:
                break
            propagate(eqs,fixed)
        except Inconsistent:
            return 0,{},dict(stats)
        after = live
        for x,i in ids.items():
            s = signs.find(i)
            if abs(s) in fixed:
                after &= allowed[x] if fixed[abs(s)]==int(s>0) else ~x
        if after==live:
            break
        stats['removed'] += live.bit_count()-after.bit_count()
        live = after
    return live,allowed,dict(stats)
