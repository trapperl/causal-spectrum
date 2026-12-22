"""Generalized Sudoku via exact cover, affine coordinates and Boolean products."""
import math
from itertools import combinations
from functools import cache
from bqp_experiment_v5 import bitlist, binary_kernel


@cache
def structure(n):
    b = math.isqrt(n)
    if b*b != n or n < 1:
        raise ValueError('side must be a positive square')
    groups = [0]*(4*n*n)
    belongs = []
    for r in range(n):
        for c in range(n):
            for d in range(n):
                block = (r//b)*b + c//b
                ids = (r*n+c, n*n+r*n+d, 2*n*n+c*n+d, 3*n*n+block*n+d)
                for i in ids:
                    groups[i] |= 1 << len(belongs)
                belongs.append(ids)
    conflicts = tuple(groups[a] | groups[b] | groups[c] | groups[d]
                      for a,b,c,d in belongs)
    return tuple(groups), conflicts


def start(grid):
    n = math.isqrt(len(grid))
    if n*n != len(grid) or any(type(d)!=int or not 0<=d<=n for d in grid):
        raise ValueError('invalid grid')
    groups, conflicts = structure(n)
    live = (1 << (n**3))-1
    for i,d in enumerate(grid):
        if d:
            live &= ~groups[i] | (1 << (n*i+d-1))
    return n,live


def singles(n,live):
    groups,conflicts = structure(n)
    while True:
        old = live
        for g in groups:
            choices = live & g
            if not choices:
                return 0
            if not choices & (choices-1):
                live &= ~(conflicts[choices.bit_length()-1] ^ choices)
        if old == live:
            return live


def read(n,live):
    if not live or live.bit_count() != n*n:
        return None
    return tuple((x.bit_length()-1)%n+1 for x in bitlist(live))


def insert(piv,row):
    while row:
        i = row.bit_length()-1
        if i not in piv:
            piv[i] = row
            return i
        row ^= piv[i]
    return -1


def forms(piv,nvar):
    """Use the project kernel on homogenized equations. Return packed affine forms."""
    if 0 in piv:
        return None
    out = [0]*(nvar+1)
    for i,v in enumerate(binary_kernel(piv.values(), (2 << nvar)-1)):
        for b in bitlist(v):
            out[b.bit_length()-1] |= 1 << i
    assert out[0] == 1
    return out


def multiply(a,b,k):
    # Low bits are constant and linear terms. Higher bits are cross products.
    out = (a & b) ^ (b if a & 1 else 0) ^ (a if b & 1 else 0)
    a &= ~1
    b &= ~1
    for x in bitlist(a | b):
        i = x.bit_length()-1
        tail = ((b if a & x else 0) ^ (a if b & x else 0)) >> (i+1)
        out ^= tail << (k+1+(i-1)*k-(i-1)*i//2)
    return out


def coordinates(n,live,stats,learning=None):
    """Expose the final affine forms and the products that still must vanish."""
    groups,conflicts = structure(n)
    columns = list(bitlist(live))
    ids = {b:i+1 for i,b in enumerate(columns)}
    units = [[ids[b] for b in bitlist(g & live)] for g in groups]
    piv = {}
    for unit in units:
        insert(piv,1 | sum(1 << j for j in unit))
    pairs = {pair for unit in units for pair in combinations(unit,2)}
    if learning is not None:
        # A trial that does not refute x can still certify x*y=0.
        for i,x in enumerate(columns,1):
            if live & groups[(x.bit_length()-1)//n] == x:
                continue
            learning['inner'] += 1
            allowed = singles(n,live & ~(conflicts[x.bit_length()-1] ^ x))
            if not allowed:
                insert(piv,1 << i)
            elif learning['pairs']:
                for y in bitlist(live ^ allowed):
                    j = ids[y]
                    pair = (min(i,j),max(i,j))
                    if pair not in pairs:
                        pairs.add(pair)
                        learning['learned'] += 1
    pairs = sorted(pairs)
    f = forms(piv,len(columns))
    while f is not None:
        k = max(f).bit_length()-1
        stats.append(k)
        if not k:
            break
        rows = {}
        for i,j in pairs:
            key = insert(rows,multiply(f[i],f[j],k))
            if key == 0:
                return None
        if not any(i<=k for i in rows):
            break
        sub = forms({i:r for i,r in rows.items() if i<=k},k)
        for i,v in enumerate(f):
            w = 0
            for b in bitlist(v):
                w ^= sub[b.bit_length()-1]
            f[i] = w
    if f is not None:
        return columns, f, pairs
    return None


def algebra(n,live,stats,learning=None):
    """Return all unrefuted candidates. Never branch."""
    system = coordinates(n,live,stats,learning)
    if system is None:
        return 0
    columns, f, _ = system
    return sum(x for j,x in enumerate(columns,1) if f[j])


def reduce_grid(n,live,stats,learning=None):
    while True:
        live = singles(n,live)
        if not live or read(n,live):
            return live
        smaller = algebra(n,live,stats,learning)
        if live == smaller:
            return live
        live = smaller


def search(n,live,limit=2):
    """Independent of the polynomial product test. Return at most limit completions."""
    groups,conflicts = structure(n)
    out = []
    def visit(live):
        live = singles(n,live)
        if not live:
            return
        if read(n,live):
            out.append(read(n,live))
            return
        unit = min((v for g in groups if (v:=live&g).bit_count()>1),key=int.bit_count)
        for bit in bitlist(unit):
            visit(live & ~(conflicts[bit.bit_length()-1] ^ bit))
            if len(out)>=limit:
                break
    visit(live)
    return out


def trial(n,live,stats,probes,*,products=True,learning=None):
    """One layer of implications. Each refutation removes one candidate forever."""
    groups,conflicts = structure(n)
    def close(v):
        return reduce_grid(n,v,stats,learning) if products else singles(n,v)
    live = close(live)
    while live and not read(n,live):
        units = sorted((u for g in groups if (u:=g&live).bit_count()>1),key=int.bit_count)
        seen = 0
        removed = False
        for unit in units:
            for bit in bitlist(unit & ~seen):
                seen |= bit
                probes[0] += 1
                if not close(live & ~(conflicts[bit.bit_length()-1] ^ bit)):
                    live = close(live ^ bit)
                    removed = True
                    break
            if removed:
                break
        if not removed:
            break
    return live
