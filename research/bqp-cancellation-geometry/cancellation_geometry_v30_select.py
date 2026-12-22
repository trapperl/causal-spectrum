"""Certify zero quadratic sums by allowing an outer bit to select a translation.

For each side of a split, solve for z in every polar kernel on that side.
On their intersection the signed derivative q_a(z) + q_a(0) is linear in z.
Equate its polynomial in the remaining outer bits to the constant one.
"""
from itertools import combinations

from bqp_experiment_v5 import binary_kernel
from cancellation_geometry_v17 import rows
from cancellation_geometry_v29_shared import linear_combination, parity, phase_at
from cancellation_geometry_v29_zero import linear_support


def add_equations(pivots, equations):
    """Insert homogeneous binary equations, with highest set bit as pivot."""
    for equation in equations:
        while equation:
            pivot = equation.bit_length() - 1
            previous = pivots[pivot]
            if not previous:
                pivots[pivot] = equation
                break
            equation ^= previous


def quadratic_character(matrix_rows, mask):
    """Extend the diagonal-free quadratic on its own polar kernel to a covector."""
    character = 0
    # binary_kernel returns one basis vector per free bit. With highest-bit
    # pivots its lowest bit is that free bit; all other free bits are zero.
    for vector in binary_kernel(matrix_rows, mask):
        if phase_at(matrix_rows, vector):
            character |= vector & -vector
    return character


def sign_reverser(pivots, anchor_rows, linear):
    """Find a kernel basis vector with odd constant derivative, if one exists."""
    add_equations(pivots, anchor_rows)
    for index, row in enumerate(pivots):
        if row:
            continue
        vector = 1 << index
        for p in range(index + 1, len(pivots)):
            if parity(pivots[p] & vector):
                vector |= 1 << p
        if parity(linear & vector) ^ phase_at(anchor_rows, vector):
            return vector
    return None


class SelectorSearch:
    def __init__(self, plan, h, *, allow_split=True):
        if not 0 <= h <= plan.k:
            raise ValueError("block width exceeds the outer dimension")
        self.plan = plan
        self.h = h
        self.allow_split = allow_split
        self.fast_rows = [rows(delta, plan.d) for delta in plan.matrix_deltas[:h]]
        mask = (1 << plan.d) - 1
        self.characters = [quadratic_character(rr, mask) for rr in self.fast_rows]
        # With the slow bits fixed, all fast-pair ANF coefficients are fixed.
        # The constant and fast-singleton coefficients may depend on slow bits.
        fast_mask = (1 << h) - 1
        self.base_terms = []
        self.singleton_terms = [[] for _ in range(h)]
        self.pair_coeffs = [[0] * h for _ in range(h)]
        for outer, coefficient in linear_support(plan).items():
            fast = outer & fast_mask
            slow = outer >> h
            if not fast:
                self.base_terms.append((slow, coefficient))
            elif fast & (fast - 1) == 0:
                self.singleton_terms[fast.bit_length() - 1].append((slow, coefficient))
            else:
                first = (fast & -fast).bit_length() - 1
                second = fast.bit_length() - 1
                self.pair_coeffs[first][second] = coefficient
                self.pair_coeffs[second][first] = coefficient

        # Each selector excludes its own polar delta and the terms containing
        # its coordinate from the equations common to its two branches.
        selectors = [None] + (list(range(h)) if allow_split else [])
        self.static = {}
        for selector in selectors:
            varying = tuple(i for i in range(h) if i != selector)
            pivots = [0] * plan.d
            for i in varying:
                add_equations(pivots, self.fast_rows[i])
            add_equations(pivots, (self.pair_coeffs[i][j]
                                   for i, j in combinations(varying, 2)))
            self.static[selector] = pivots, varying

    @staticmethod
    def coefficient(terms, high):
        result = 0
        for needed, value in terms:
            if needed & high == needed:
                result ^= value
        return result

    def block(self, high):
        """Return (selector, z0, z1) or None for this slow assignment."""
        if not 0 <= high < 1 << (self.plan.k - self.h):
            raise ValueError("slow assignment outside the domain")
        anchor = self.plan.initial_matrix ^ linear_combination(
            self.plan.matrix_deltas[self.h:], high)
        anchor_rows = rows(anchor, self.plan.d)
        linear = self.coefficient(self.base_terms, high)
        singletons = [self.coefficient(terms, high) for terms in self.singleton_terms]
        slopes = [value ^ character for value, character in zip(singletons, self.characters)]
        for axis, (static, varying) in self.static.items():
            pivots = static.copy()
            add_equations(pivots, (slopes[i] for i in varying))
            first = sign_reverser(pivots, anchor_rows, linear)
            if first is None:
                continue
            if axis is None:
                return None, first, first
            # Fixing a_axis = 1 adds L_axis to the constant coefficient and
            # L_(i,axis) to each surviving singleton coefficient.
            pivots = static.copy()
            add_equations(pivots, (slopes[i] ^ self.pair_coeffs[axis][i] for i in varying))
            other_rows = [r ^ s for r, s in zip(anchor_rows, self.fast_rows[axis])]
            second = sign_reverser(pivots, other_rows, linear ^ singletons[axis])
            if second is not None:
                return axis, first, second
        return None


def selector_certificates(plan, h, *, allow_split=True):
    """Find a fixed witness first, then try each fast coordinate in order."""
    search = SelectorSearch(plan, h, allow_split=allow_split)
    results = {}
    for high in range(1 << (plan.k - h)):
        witness = search.block(high)
        if witness is not None:
            results[high] = witness
    return results
