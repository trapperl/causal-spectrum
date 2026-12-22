"""Carry an exact binary quadratic factorization across alternating rank-two updates.

Columns of the maintained basis form hyperbolic pairs followed by radical
vectors. Each column carries the value of the original zero-linear-term
quadratic. A symplectic transvection concentrates the symplectic part of u
into one coordinate. A second concentrates the remaining part of v outside
that pair. Radical column additions concentrate both radical components
into at most two coordinates. These changes preserve the old polar form.

The update u v^T + v u^T then touches at most six coordinates, including
the partners of touched hyperbolic coordinates. Refactor that block and
retain every other pair and radical vector. The sign correction includes
the Boolean-square term (u & v). This handles singular matrices, radical
characters, and transitions that change rank.
"""
from itertools import combinations
from random import Random


def bit_indices(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length()-1
        mask ^= low


def parity(bits):
    return bits.bit_count() & 1


def pack_rows(rows, n):
    return sum(v << (i*n) for i,v in enumerate(rows))


def unpack_rows(packed, n):
    mask = (1<<n)-1
    return [(packed >> (i*n)) & mask for i in range(n)]


def wedge(u, v, n):
    return pack_rows([((v if u>>i&1 else 0) ^ (u if v>>i&1 else 0)) for i in range(n)], n)


def rank_two_factors(packed, n):
    """Return exact wedge factors for rank two; otherwise return None."""
    if not packed:
        return None
    rows = unpack_rows(packed,n)
    u = next(x for x in rows if x)
    v = rows[(u & -u).bit_length()-1]
    return (u,v) if wedge(u,v,n) == packed else None


def decompose(vectors, rows, signs):
    """In-place symplectic Gram-Schmidt, with signs on the new columns."""
    size = len(vectors)
    active = (1<<size)-1
    pairs = []
    while True:
        i = next((x for x in bit_indices(active) if rows[x]&active), None)
        if i is None:
            break
        j = ((rows[i]&active) & -(rows[i]&active)).bit_length()-1
        pairs.extend(((vectors[i],signs[i]), (vectors[j],signs[j])))
        active ^= (1<<i)|(1<<j)
        left, right = rows[j]&active, rows[i]&active
        for k in bit_indices(left|right):
            a = (left>>k)&1
            b = (right>>k)&1
            if a:
                vectors[k] ^= vectors[i]
                signs[k] ^= signs[i]
                rows[k] ^= right
            if b:
                vectors[k] ^= vectors[j]
                signs[k] ^= signs[j]
                rows[k] ^= left
            signs[k] ^= a & b
    return pairs, [(vectors[k],signs[k]) for k in bit_indices(active)]


class DynamicQuadratic:
    def __init__(self, n, packed_matrix):
        self.n = n
        self.evens = sum(1<<i for i in range(0,n,2))
        self.rebuild(packed_matrix)

    def set_blocks(self, pairs, radical):
        columns = pairs + radical
        self.rank = len(pairs)
        self.columns = [v for v,q in columns]
        self.signs = sum(q<<i for i,(_,q) in enumerate(columns))

    def rebuild(self, packed_matrix):
        self.set_blocks(*decompose([1<<i for i in range(self.n)],
                                  unpack_rows(packed_matrix,self.n), [0]*self.n))

    def transformed(self, linear):
        result = 0
        for i, v in enumerate(self.columns):
            result |= parity(v & linear) << i
        return result

    def gap(self, linear, constant):
        # Any radical carrying a nontrivial character forces exact zero.
        q = self.signs ^ self.transformed(linear)
        if q >> self.rank:
            return 0
        negative = constant ^ parity((q & (q>>1)) & self.evens)
        scale = 1 << (self.n-self.rank//2)
        return -scale if negative else scale

    def concentrate(self, u, v, allowed):
        """Map u's allowed symplectic part to one bit, preserving J."""
        sub = u & allowed
        if not sub:
            return u,v,0
        pivot = (sub & -sub).bit_length()-1
        target = 1 << (pivot^1)
        changed = sub ^ target
        # J interchanges the two coordinates of each hyperbolic pair.
        t = ((changed & self.evens)<<1) | ((changed>>1)&self.evens)
        vector = 0
        for i in bit_indices(t):
            vector ^= self.columns[i]
        q_t = parity((t & self.signs) ^ (t & (t>>1) & self.evens))
        for i in bit_indices(changed):
            self.columns[i] ^= vector
        if not q_t:
            self.signs ^= changed
        if parity(t & v):
            v ^= changed
        return u ^ changed, v, (1<<pivot)|target

    def concentrate_radical(self, u, v, allowed):
        sub = u & allowed
        if not sub:
            return u,v,0
        target = sub & -sub
        i = target.bit_length()-1
        changed = sub ^ target
        for j in bit_indices(changed):
            self.columns[j] ^= self.columns[i]
        if self.signs & target:
            self.signs ^= changed
        if v & target:
            v ^= changed
        return u ^ changed, v, target

    def update(self, new_packed, delta_factors):
        """Caller supplies preverified wedge of old XOR new, or None to rebuild."""
        if delta_factors is None:
            self.rebuild(new_packed)
            return
        orig_u, orig_v = delta_factors
        u, v = self.transformed(orig_u), self.transformed(orig_v)
        sym = (1<<self.rank)-1
        rad = ((1<<self.n)-1)^sym
        u,v,pair1 = self.concentrate(u,v,sym)
        v,u,pair2 = self.concentrate(v,u,sym^pair1)
        u,v,r1 = self.concentrate_radical(u,v,rad)
        v,u,r2 = self.concentrate_radical(v,u,rad^r1)
        self.signs ^= (u & v) ^ self.transformed(orig_u & orig_v)
        touched = pair1|pair2|r1|r2
        block = list(bit_indices(touched))
        local = []
        for i in block:
            row = ((1<<(i^1)) if i<self.rank else 0)
            if u>>i&1:
                row ^= v
            if v>>i&1:
                row ^= u
            local.append(sum(((row>>j)&1)<<k for k,j in enumerate(block)))
        new_pairs, new_rad = decompose([self.columns[i] for i in block],local,
                                       [(self.signs>>i)&1 for i in block])
        pairs = [(self.columns[i],(self.signs>>i)&1) for i in bit_indices(sym & ~touched)]
        radicals = [(self.columns[i],(self.signs>>i)&1) for i in bit_indices(rad & ~touched)]
        self.set_blocks(pairs+new_pairs, radicals+new_rad)


class PackedDynamicQuadratic(DynamicQuadratic):
    """Same update with packed basis columns; updates preserve unaffected slots."""
    def __init__(self, n, packed_matrix):
        self.lane = 1 << n.bit_length()
        self.ones = sum(1 << (self.lane*i) for i in range(n))
        self.gather = sum(1 << ((self.lane-1)*i) for i in range(n))
        self.center = (self.lane-1)*max(0,n-1)
        self.mask = (1<<n)-1
        super().__init__(n,packed_matrix)

    def set_blocks(self,pairs,radical):
        columns = pairs+radical
        self.rank = len(pairs)
        self.packed = sum(v << (self.lane*i) for i,(v,q) in enumerate(columns))
        self.signs = sum(q << i for i,(v,q) in enumerate(columns))

    def col(self,i):
        return (self.packed>>(self.lane*i)) & self.mask

    def transformed(self,linear):
        bits = self.packed & (self.ones * linear)
        shift = 1
        while shift < self.lane:
            bits ^= bits >> shift
            shift *= 2
        return (((bits & self.ones)*self.gather) >> self.center) & self.mask

    def add_columns(self, which, vec):
        lanes = (which*self.gather) & self.ones
        self.packed ^= vec*lanes

    def concentrate(self,u,v,allowed):
        sub = u&allowed
        if not sub:
            return u,v,0
        low = sub & -sub
        target = (low<<1) if (low&self.evens) else (low>>1)
        changed = sub ^ target
        t = ((changed&self.evens)<<1) | ((changed>>1)&self.evens)
        vec = 0
        for i in bit_indices(t):
            vec ^= self.col(i)
        self.add_columns(changed,vec)
        if not parity((t&self.signs) ^ (t&(t>>1)&self.evens)):
            self.signs ^= changed
        return u^changed,v^(changed if parity(t&v) else 0),low|target

    def concentrate_radical(self,u,v,allowed):
        sub = u & allowed
        if not sub:
            return u,v,0
        low = sub & -sub
        changed = sub ^ low
        self.add_columns(changed,self.col(low.bit_length()-1))
        if self.signs & low:
            self.signs ^= changed
        return u^changed,v^(changed if v&low else 0),low

    def update(self,new_packed,delta_factors):
        if delta_factors is None:
            self.rebuild(new_packed)
            return
        orig_u,orig_v=delta_factors
        u,v=self.transformed(orig_u),self.transformed(orig_v)
        sym=(1<<self.rank)-1;rad=self.mask^sym
        u,v,p1=self.concentrate(u,v,sym)
        v,u,p2=self.concentrate(v,u,sym^p1)
        u,v,r1=self.concentrate_radical(u,v,rad)
        v,u,r2=self.concentrate_radical(v,u,rad^r1)
        self.signs ^= (u&v)^self.transformed(orig_u&orig_v)
        touched=p1|p2|r1|r2
        block=list(bit_indices(touched))
        local=[]
        for i in block:
            row=(1<<(i^1)) if i<self.rank else 0
            if u>>i&1:row^=v
            if v>>i&1:row^=u
            local.append(sum(((row>>j)&1)<<k for k,j in enumerate(block)))
        pairs,radicals=decompose([self.col(i) for i in block],local,
                                 [(self.signs>>i)&1 for i in block])
        rank=self.rank-(sym&touched).bit_count()+len(pairs)
        # Hyperbolic slots form a prefix. Include the single boundary pair
        # (or two formerly radical slots) if this update changes the rank.
        for i in range(min(self.rank,rank),max(self.rank,rank)):
            if touched>>i&1:continue
            dest = pairs if i<self.rank else radicals
            dest.append((self.col(i),(self.signs>>i)&1))
            touched |= 1<<i
        self.rank=rank
        for i,(vec,sign) in zip(bit_indices(touched),pairs+radicals):
            self.packed ^= (self.col(i)^vec)<<(self.lane*i)
            if ((self.signs>>i)&1)!=sign:
                self.signs ^= 1<<i


def tests(cls=DynamicQuadratic):
    from cancellation_geometry_v17 import qgap
    total = 0
    # All alternating forms through dimension four, all rank-two neighbors,
    # every linear character, and both signs; same object crosses rank boundaries.
    for n in range(1,5):
        pairs = list(combinations(range(n),2))
        deltas = [wedge(1<<i,1<<j,n) for i,j in pairs]
        matrices = [0]
        for d in deltas:
            matrices += [m^d for m in matrices]
        neighbors = [(m, rank_two_factors(m,n)) for m in matrices]
        for m in matrices:
            obj = cls(n,m)
            current = m
            for d,factors in neighbors:
                if not factors:
                    continue
                current ^= d
                obj.update(current,factors)
                rr = unpack_rows(current,n)
                for l in range(1<<n):
                    for c in (0,1):
                        assert obj.gap(l,c) == qgap(rr,l,c)
                        total += 1
    rng = Random(29012)
    for n in (5,12,47):
        current = 0
        obj = cls(n, current)
        for _ in range(1000):
            u,v = rng.getrandbits(n),rng.getrandbits(n)
            d = wedge(u,v,n)
            current ^= d
            obj.update(current,rank_two_factors(d,n))
            l,c = rng.getrandbits(n),rng.randrange(2)
            assert obj.gap(l,c)==qgap(unpack_rows(current,n),l,c)
            total += 1
    print(f"Passed {total} signed quadratic queries",flush=True)


if __name__ == '__main__':
    tests()
    tests(PackedDynamicQuadratic)
