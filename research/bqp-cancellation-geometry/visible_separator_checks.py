"""Discover parity-sensitive separators and check the reduced identity exactly on small inputs."""
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import bitlist, reference
from cancellation_geometry_v9 import value
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import span
from cancellation_geometry_v21 import echelon
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks, walsh
from cancellation_geometry_v45 import layout, monomial_oracle, predicate
from cancellation_geometry_v61 import check_phase, support_equations
from separator_walsh_checks import assignments
from supported_quadratic_checks import independent_walsh


def column_space(readout, n):
    offset, directions, _ = affine_space(support_equations(readout, n), n)
    columns = {bit: sum(1 << i for i, d in enumerate(directions) if bit & d)
               for bit in bitlist((1 << n)-1)}
    return offset, directions, columns


def reduce_column(col, basis):
    for pivot in sorted(basis, reverse=True):
        if col & pivot:
            col ^= basis[pivot]
    return col


def discover(first, columns, width, cap):
    """Find a separator of minimum visible rank up to cap, given a fixed block width."""
    if width < 1 or cap < 0:
        raise ValueError("positive width and nonnegative rank cap required")
    graph = {bit: 0 for bit in columns}
    for term in first:
        for bit in bitlist(term):
            graph[bit] |= term ^ bit
    live = sum(graph)

    def visit(basis, left):
        separator = sum(bit for bit, col in columns.items() if not reduce_column(col, basis))
        remaining = live ^ separator
        pieces = []
        while remaining:
            frontier = remaining & -remaining
            piece = 0
            while frontier:
                bit = frontier & -frontier
                piece |= bit
                if piece.bit_count() > width:
                    if left:
                        for col in dict.fromkeys(columns[v] for v in bitlist(piece)):
                            result = visit(echelon([*basis.values(), col]), left-1)
                            if result is not None:
                                return result
                    return None
                frontier = ((frontier ^ bit) | graph[bit]) & remaining & ~piece
            remaining ^= piece
            pieces.append(piece)
        return separator, pieces, len(basis)

    for rank in range(cap+1):
        found = visit({}, rank)
        if found is not None:
            return found
    return None


def reduced_expectation(first, readout, n, shift, separator, pieces, differences):
    """Exact small-input oracle; normalize uniform a,u, and the component amplitudes."""
    total = 0
    for a in assignments(separator):
        for difference in differences:
            b = a ^ difference
            outer = value(first, a) ^ value(first, b) ^ ((b & shift).bit_count() % 2)
            terms = [(0, 1)]
            for piece in pieces:
                points = sorted(assignments(piece))
                amplitudes = []
                for row in (a,b):
                    signs = [(-1)**(value(first, row | x) ^ value(first, row)) for x in points]
                    amplitudes.append(dict(zip(points, walsh(signs))))
                x, y = amplitudes
                terms = [(w | v, mass*x[v]*y[v ^ (piece & shift)])
                         for w, mass in terms for v in points if x[v] and y[v ^ (piece & shift)]]
            for u in assignments(separator):
                sign = outer ^ ((difference & u).bit_count() % 2)
                total += sum(mass * (-1)**(sign ^ value(readout, u | w)) for w,mass in terms)
    return Fraction(total, 1 << (2*n))


def chain(m):
    if m < 2 or m % 2:
        raise ValueError("positive even number of links required")
    b, d = 1, 2
    z = [1 << (2+i) for i in range(m+1)]
    x = [1 << (m+3+i) for i in range(m)]
    first = {b|d} | {z[i]|x[i]|z[i+1] for i in range(m)}
    weight = {0, *z} | {x[i]|x[i+m//2] for i in range(m//2)}
    second = {b|d|monomial for monomial in weight}
    return 2*m+3, first, second


def gate_plan(gates, output, width, cap):
    for data, prefix, m1, middle, m2, measured, flip in phase_blocks(gates, output):
        n = len(data)
        try:
            first = predicate(data, prefix[n:], m1)
            second = predicate(data, middle, m2)
            check_phase(first,n,3)
            check_phase(second,n,4)
        except Unsupported:
            continue
        shift = sum(1 << i for i, wire in enumerate(data) if wire in measured)
        readout = derivative(second, shift)
        offset, directions, columns = column_space(readout, n)
        plan = discover(first, columns, width, cap)
        if plan is not None:
            separator, pieces, rank = plan
            basis = list(echelon([d & separator for d in directions]).values())
            assert len(basis) == rank
            differences = [v ^ (offset & separator) for v in span(basis)]
            return first, readout, n, shift, flip, separator, pieces, differences
    return None


def brute_minimum(first, columns, width):
    live = sum(columns)
    def valid(mask):
        left = live ^ mask
        while left:
            piece = left & -left
            while True:
                grow = piece
                for term in first:
                    if term & piece:
                        grow |= term & left
                if grow == piece:
                    break
                piece = grow
            if piece.bit_count() > width:
                return False
            left ^= piece
        return True
    return min(len(echelon([columns[v] for v in bitlist(s)]))
               for s in assignments(live) if valid(s))


def main():
    rng = Random(192351)
    shifted = refused = 0
    for i in range(60):
        n = 2 + i % 5
        shift = rng.randrange(1, 1 << n)
        f = {m for m in range(1 << n) if m.bit_count() <= 3 and rng.random() < .23}
        g = {m for m in range(1 << n) if m.bit_count() <= 4 and rng.random() < .18}
        r = derivative(g, shift)
        offset, directions, columns = column_space(r,n)
        width = 1 + i%2
        opt = brute_minimum(f, columns, width)
        plan = discover(f, columns, width, opt)
        assert plan is not None and plan[2] == opt
        if opt:
            assert discover(f, columns, width, opt-1) is None
            refused += 1
        s, pieces, _ = plan
        space = span(echelon([d & s for d in directions]).values())
        diffs = [x ^ (offset & s) for x in space]
        shifted += 0 not in diffs
        e = reduced_expectation(f,r,n,shift,s,pieces,diffs)
        assert (1-e)/2 == independent_walsh(f,g,n,shift)
    assert shifted and refused
    print("60 Walsh and exhaustive minimum-rank comparisons;", shifted,
          "affine cosets excluding zero;", refused, "checked refusals")
    for m in (2,4,6,8,20,40):
        n,f,g = chain(m)
        gates, output = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g)),[0])
        plan = gate_plan(gates,output,1,1)
        assert plan is not None
        ff,r,nn,shift,flip,s,pieces,diffs = plan
        assert ff == f and nn == n and not flip and shift == 1 and len(diffs)==2
        p = (1-Fraction(1,1 << m))/4
        if m <= 6:
            assert independent_walsh(f,g,n,shift) == p
        if m == 2:
            assert (1-reduced_expectation(f,r,n,shift,s,pieces,diffs))/2 == p
            assert reference(gates,output)[0] == p
        print("links", m, "separator bits", s.bit_count(), "differences", len(diffs),
              "formula", p, "direct Walsh" if m<=6 else "discovery only")


if __name__ == "__main__":
    main()
