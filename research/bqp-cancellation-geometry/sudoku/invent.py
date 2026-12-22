"""Synthesize equations from allowed tuples, with no names or examples of solutions."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from math import prod

from bqp_experiment_v5 import binary_kernel, bitlist


@dataclass(frozen=True)
class Model:
    features: tuple
    laws: tuple
    trace: tuple
    exact: bool

    def accepts(self, row):
        x = encode(self.features,row)
        return all((law & x).bit_count()%2==0 for law in self.laws)


def encode(features,row):
    return sum(1<<i for i,f in enumerate(features) if all(row[j]==v for j,v in f))


def violates(x,laws):
    return any((x & r).bit_count()%2 for r in laws)


def learn(sizes, allowed, degree=3, budget=4096):
    """Learn a conjunction of XOR equations on indicators and their products."""
    sizes = tuple(sizes)
    if any(type(d)!=int or d<1 for d in sizes) or degree<1 or budget<1:
        raise ValueError('positive dimensions and bounds required')
    good = tuple(sorted(set(map(tuple,allowed))))
    if any(len(t)!=len(sizes) or any(not 0<=x<d for x,d in zip(t,sizes)) for t in good):
        raise ValueError('tuple outside domain')
    return _learn(sizes,good,degree,budget)


@lru_cache(2048)
def _learn(sizes,good,degree,budget):
    features = [()]+[((i,v),) for i,d in enumerate(sizes) for v in range(1,d)]
    trace = []
    universe = tuple(product(*(range(d) for d in sizes))) if prod(sizes)<=budget else None
    bad = () if universe is None else sorted(set(universe)-set(good))
    while True:
        rows = [encode(features,r) for r in good]
        laws = tuple(binary_kernel(rows,(1<<len(features))-1))
        missed = [t for t in bad if not violates(encode(features,t),laws)]
        if not missed or degree==1:
            break
        # One forbidden point still looks like a binary sum of allowed ones.
        # Seek a new observable that breaks that particular explanation.
        basis = {}
        def reduce(x,tag):
            while x:
                lead = x.bit_length()-1
                if lead not in basis:
                    break
                y,t = basis[lead]
                x ^= y
                tag ^= t
            return x,tag
        for i,row in enumerate(rows):
            v,t = reduce(row,1<<i)
            if v:
                basis[v.bit_length()-1] = v,t
        def candidates():
            for k in range(2,min(len(sizes),degree)+1):
                for indices in combinations(range(len(sizes)),k):
                    for vals in product(*(range(1,sizes[i]) for i in indices)):
                        yield tuple(zip(indices,vals))
        feature = None
        for target in missed:
            rem,mask = reduce(encode(features,target),0)
            if rem:
                raise ArithmeticError('bad span witness')
            witness = [good[b.bit_length()-1] for b in bitlist(mask)]
            def breaks(f):
                return sum(all(r[j]==v for j,v in f) for r in witness+[target])%2
            feature = next((f for f in candidates() if breaks(f)),None)
            if feature is not None:
                break
        if feature is None:
            break
        trace.append((target,tuple(witness),feature))
        features.append(feature)
    return Model(tuple(features),laws,tuple(trace),universe is not None and not missed)


def linear(rows):
    """Row elimination, constant at bit 0. Return affine forms in the free bits or None."""
    piv = {}
    for r in rows:
        while r>1:
            j = r.bit_length()-1
            if j not in piv:
                piv[j] = r
                break
            r ^= piv[j]
        if r==1:
            return None
    values = {0:1}
    for j in sorted(piv):
        r = piv[j] ^ (1<<j)
        free = 0
        while r>1:
            k = r.bit_length()-1
            if k in piv:
                r ^= piv[k]
            else:
                free |= 1<<k
                r ^= 1<<k
        r |= free
        piv[j] = r ^ (1<<j)
        values[j] = r
    return values


def possible(forms, columns, encoded):
    """Test one local tuple against the projected global system."""
    piv = {}
    for k,j in enumerate(columns):
        r = forms.get(j,1<<j) ^ ((encoded>>k)&1)
        while r>1:
            lead = r.bit_length()-1
            if lead not in piv:
                piv[lead] = r
                break
            r ^= piv[lead]
        if r==1:
            return False
    return True


def solve(sizes, tables, *, degree=2, lift=False, budget=512, audit=None):
    """No branch or speculative commitment. Relearn after any domain deletion."""
    sizes = tuple(sizes)
    if any(type(d)!=int or d<1 for d in sizes):
        raise ValueError('invalid domain')
    data = []
    for scope,rows in tables:
        scope = tuple(scope)
        rows = tuple(sorted(set(map(tuple,rows))))
        if len(set(scope))!=len(scope) or any(not 0<=j<len(sizes) for j in scope):
            raise ValueError('use distinct in-range variables')
        if any(len(t)!=len(scope) or any(not 0<=v<sizes[j] for j,v in zip(scope,t)) for t in rows):
            raise ValueError('invalid relation')
        data.append((scope,rows))
    domains = [tuple(range(s)) for s in sizes]
    stats = Counter()
    while True:
        stats['rounds'] += 1
        ids = {():0}
        def bit(f):
            return 1<<ids.setdefault(f,len(ids))
        equations = set()
        tests = []
        local = [set(d) for d in domains]
        for scope,rows in data:
            alive = [t for t in rows if all(x in domains[j] for x,j in zip(t,scope))]
            if not alive:
                return 'unsat',None,dict(stats)
            for k,j in enumerate(scope):
                local[j].intersection_update(t[k] for t in alive)
            current = tuple(tuple(domains[i]) for i in scope)
            table = [tuple(d.index(v) for d,v in zip(current,t)) for t in alive]
            m = learn(tuple(map(len,current)),table,degree,budget)
            stats['extra_features'] += len(m.trace)
            coords = [bit(tuple(sorted((scope[k],current[k][v]) for k,v in f))) for f in m.features]
            tests.append((scope,alive,table,m.features,[x.bit_length()-1 for x in coords]))
            for law in m.laws:
                equations.add(sum(coords[x.bit_length()-1] for x in bitlist(law)))
        # Optional generic multiplication. Use the identities of indicator bits.
        if lift:
            keys = list(ids)
            atoms = [f[0] for f in keys if len(f)==1]
            for r in list(equations):
                terms = [keys[b.bit_length()-1] for b in bitlist(r)]
                if any(len(f)>1 for f in terms):
                    continue
                for a in atoms:
                    row = 0
                    for f in terms:
                        if not f or f[0]==a:
                            row ^= bit((a,))
                        elif f[0][0]!=a[0]:
                            row ^= bit(tuple(sorted((a,f[0]))))
                    if row:
                        equations.add(row)
        stats['peak_columns'] = max(stats['peak_columns'],len(ids))
        forced = linear(sorted(equations,key=lambda r:(r.bit_count(),r)))
        if forced is None or not all(local):
            return 'unsat',None,dict(stats)
        updated = []
        for scope,alive,table,features,columns in tests:
            keep = tuple(t for t,u in zip(alive,table) if possible(forced,columns,encode(features,u)))
            if not keep:
                return 'unsat',None,dict(stats)
            for k,j in enumerate(scope):
                local[j].intersection_update(t[k] for t in keep)
            updated.append((scope,keep))
            stats['rejected'] += len(alive)-len(keep)
        for i,d in enumerate(domains):
            for x in d[1:]:
                val = forced.get(ids.get(((i,x),)))
                if val==1:
                    local[i].intersection_update([x])
                elif val==0:
                    local[i].discard(x)
            if not local[i]:
                return 'unsat',None,dict(stats)
        new = [tuple(sorted(d)) for d in local]
        if audit:
            audit(tuple(domains),tuple(new))
        if all(len(d)==1 for d in new):
            ans = tuple(d[0] for d in new)
            if any(tuple(ans[i] for i in scope) not in rows for scope,rows in data):
                return 'unsat',None,dict(stats)
            return 'sat',ans,dict(stats)
        if new==domains and data==updated:
            return 'unknown',None,dict(stats)
        domains,data = new,updated
