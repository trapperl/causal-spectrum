"""Compile products of affine Boolean forms by fixing shared parities."""
from dataclasses import dataclass
from parity_sets import basis
from .sudoku import bitlist, coordinates, forms, insert, singles, start


def remainder(x, controls):
    for p in controls:  # echelon basis with increasing low pivots
        if x & (p & -p):
            x ^= p
    return x


def uncovered(pairs, controls):
    for x, y in pairs:
        a, b = remainder(x, controls), remainder(y, controls)
        if a and b and a != b:
            return a, b
    return None


def packing(pairs):
    """Return a fast cover. Half its length is a certified lower bound."""
    controls = ()
    for x, y in pairs:
        a, b = remainder(x, controls), remainder(y, controls)
        if a and b and a != b:
            controls = basis((*controls, a, b))
    return controls


def minimum(pairs, limit):
    """Return minimum controls or None if the minimum exceeds limit."""
    if type(limit) is not int or limit < 0:
        raise ValueError('nonnegative integer limit required')
    pairs = tuple(pairs)
    upper = packing(pairs)

    def visit(controls, left):
        pair = uncovered(pairs, controls)
        if pair is None:
            return controls
        if left:
            a, b = pair
            for row in (a, b, a ^ b):
                answer = visit(basis((*controls, row)), left-1)
                if answer is not None:
                    return answer
        return None

    for d in range(len(upper)//2, min(limit+1, len(upper))):
        answer = visit((), d)
        if answer is not None:
            return answer
    return upper if len(upper) <= limit else None


@dataclass(frozen=True)
class System:
    placements: tuple  # one-bit board masks
    expressions: tuple  # bit zero is the constant, remaining bits are variables
    products: tuple
    planes: tuple  # distinct 2-dimensional spans, without constants

    @property
    def dimension(self):
        return max(0, max(self.expressions, default=0).bit_length()-1)


def prepare(grid):
    n, live = start(grid)
    live = singles(n, live)
    if not live:
        return None
    system = coordinates(n, live, [])
    if system is None:
        return None
    cols, f, pairs = system
    products = tuple(sorted({(f[i], f[j]) for i, j in pairs}))
    planes = set()
    for x, y in products:
        a, b = x >> 1, y >> 1
        if a and b and a != b:
            planes.add(tuple(sorted((a, b, a ^ b)))[:2])
    return System(tuple(cols), tuple(f[1:]), products, tuple(sorted(planes)))


def substitute(expr, mapping):
    result = 0
    for bit in bitlist(expr):
        result ^= mapping[bit.bit_length()-1]
    return result


def affine_product(x, y):
    """Multiply after slicing. Nonzero linear parts must coincide."""
    if x < 2:
        return y if x else 0
    if y < 2:
        return x if y else 0
    if x >> 1 != y >> 1:
        raise ValueError('nonlinear product survived')
    return x if x == y else 0


@dataclass(frozen=True)
class Answer:
    count: int
    possible: int
    forced: int


def evaluate(system, controls):
    """All completions and all unary supports in a single partition."""
    controls = basis(controls)
    k = system.dimension
    if any(p >> k for p in controls) or uncovered(system.planes, controls):
        raise ValueError('invalid controls')
    total = possible = forced = 0
    for values in range(1 << len(controls)):
        equations = {}
        for j, p in enumerate(controls):
            insert(equations, (p << 1) | ((values >> j) & 1))
        mapping = forms(equations, k)
        affine = {e: substitute(e, mapping) for e in system.expressions}
        rows = {}
        for x, y in system.products:
            insert(rows, affine_product(affine[x], affine[y]))
            if 0 in rows:
                break
        else:
            dim = k - len(controls)
            free = forms(rows, dim)
            fixed = 0
            for bit, e in zip(system.placements, system.expressions):
                v = substitute(affine[e], free)
                if v:
                    possible |= bit
                if v == 1:
                    fixed |= bit
            forced = (forced & fixed) if total else fixed
            total += 1 << (dim - len(rows))
    return Answer(total, possible, forced)


def solve(grid, limit=8):
    """None means over budget. An Answer with count zero means inconsistent."""
    system = prepare(grid)
    if system is None:
        return Answer(0, 0, 0)
    controls = minimum(system.planes, limit)
    return None if controls is None else evaluate(system, controls)
