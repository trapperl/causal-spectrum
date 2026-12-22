"""Construct the selector-width obstruction. No changes to the solver.

Internally an affine form has its constant in bit zero. Bit j+1 is the
coefficient of variable j. The factors() adapter uses the existing API.
"""
from dataclasses import dataclass

from .rank_selection import affine, labels, parity


def factors(pairs):
    return tuple(tuple(affine(v >> 1, v & 1) for v in pair) for pair in pairs)


def selected(pairs, y):
    return tuple(pair[(y >> i) & 1] for i, pair in enumerate(pairs))


def combine(rows, mask):
    out = 0
    for i in labels(mask):
        out ^= rows[i]
    return out


def dependence(rows):
    """Give one combination equal to 1 and a basis for the freedom in it."""
    basis, nullspace = {}, []
    for i, row in enumerate(rows):
        tag = 1 << i
        while row:
            j = row.bit_length()-1
            if j not in basis:
                basis[j] = row, tag
                break
            v, u = basis[j]
            row ^= v
            tag ^= u
        if not row:
            nullspace.append(tag)
    return (basis[0][1] if 0 in basis else None), tuple(nullspace)


@dataclass(frozen=True)
class Split:
    inputs: int
    gates: tuple
    pairs: tuple

    @property
    def wires(self):
        return self.inputs + len(self.gates)

    @property
    def n(self):
        return 2*self.wires + self.inputs

    @property
    def half(self):
        return len(self.pairs)//2

    def evaluate(self, x):
        if not 0 <= x < 1 << self.inputs:
            raise ValueError("bad input")
        for j, (op, a, b) in enumerate(self.gates, self.inputs):
            u, v = x >> a & 1, x >> b & 1
            x |= (u & v if op == "and" else u | v) << j
        return x

    def side(self, x, right):
        """Return the local selectors. Try the private factor first."""
        values = self.evaluate(x)
        if (values >> (self.wires-1)) != 1-right:
            raise ValueError("wrong output for this side")
        point = 1 | values << (1+right*self.wires) | x << (1+2*self.wires)
        bits = 0
        for i in range(self.half*right, self.half*(right+1)):
            a, b = self.pairs[i]
            choice = parity(a, point)
            if choice and parity(b, point):
                raise AssertionError("invalid local encoding")
            bits |= choice << i
        return bits

    def tiles(self, a, b, w):
        """Read off one entry of each tile for a positive/negative pair."""
        mask = (1 << self.inputs)-1
        left = (w >> (self.half-self.inputs)) & a & mask
        right = (w >> (2*self.half-self.inputs)) & ~b & mask
        if left != right or left.bit_count() % 2 != 1:
            raise ValueError("invalid tile identity")
        return left


def split(inputs, gates):
    """Topological binary AND/OR circuit. Last wire is the output."""
    gates = tuple(gates)
    if inputs < 1 or any(op not in ("and", "or") or not 0 <= a < i or
                         not 0 <= b < i for i, (op, a, b) in enumerate(gates, inputs)):
        raise ValueError("bad circuit")
    width = inputs + len(gates)
    pairs = []
    for right in (0, 1):
        z = [1 << (1+2*width+i) for i in range(inputs)]
        v = [1 << (1+right*width+i) for i in range(width)]
        for j, (op, a, b) in enumerate(gates, inputs):
            p, q, t = v[a], v[b], v[j]
            if op == "and":
                pairs.extend(((p, q ^ t), (1 ^ p, t)))
            else:
                pairs.extend(((p, 1 ^ t), (1 ^ p, t ^ q)))
        pairs.append((v[-1] ^ (1-right), 1))
        for i in range(inputs):
            pairs.append((v[i] ^ right, z[i] ^ (1-right)))
    return Split(inputs, gates, tuple(pairs))


@dataclass(frozen=True)
class Routed:
    original: Split
    slots: int
    n: int
    pairs: tuple

    def restriction(self, placement):
        """Placement maps each original check to a distinct slot.

        Return the fixed selector bits for guards, plus the affine images of
        every variable, prefixed by the image of 1. Unused slots map to zero.
        """
        m, s = len(self.original.pairs), self.slots
        if (len(placement) != m or len(set(placement)) != m
                or any(not 0 <= j < s for j in placement)):
            raise ValueError("placement must be an injection")
        images = [1 << j for j in range(1+self.original.n)] + [0]*(self.n-self.original.n)
        guard_bits = 0
        for i, j in enumerate(placement):
            start = 1+self.original.n+2*j
            images[start:start+2] = self.original.pairs[i]
            if j < s-1:
                images[1+self.original.n+2*s+i*(s-1)+j] = 1
            guard_bits |= 3 << (s+2*(i*s+j))
        return guard_bits, images


def route(instance, slots=None):
    """An odd vector of guards per original check. The first slots pairs
    are the only checks whose selectors must vary on a chosen restriction.
    Use slots=len(pairs) for one read, or 4*len(pairs)**2 for the log bound.
    """
    m, n = len(instance.pairs), instance.n
    s = m if slots is None else slots
    if s < m:
        raise ValueError("too few slots")
    pairs = [(1 << (1+n+2*j), 1 << (2+n+2*j)) for j in range(s)]
    for i, (a, b) in enumerate(instance.pairs):
        offset = 1+n+2*s+i*(s-1)
        for j, (p, q) in enumerate(pairs[:s]):
            flag = 1 << (offset+j) if j < s-1 else 1 ^ (((1 << (s-1))-1) << offset)
            pairs.extend(((flag, p ^ a), (flag, q ^ b)))
    return Routed(instance, s, n+2*s+m*(s-1), tuple(pairs))


def place_bits(y, placement):
    return sum(1 << placement[i] for i in labels(y))


def pull_outputs(w, placement):
    return sum(((w >> j) & 1) << i for i, j in enumerate(placement))


def segments(schedule, slots, k):
    """Interval masks for the read-k proof. Include unread slots."""
    if k < 1 or slots < 4*k:
        raise ValueError("need k positive and at least 4*k slots")
    size = slots//(2*k)
    masks, counts = [0]*slots, [0]*slots
    for t, j in enumerate(schedule):
        if not 0 <= j < slots:
            raise ValueError("bad slot")
        counts[j] += 1
        if counts[j] > k:
            raise ValueError("exceeded read bound")
        masks[j] |= 1 << (t//size)
    return masks
