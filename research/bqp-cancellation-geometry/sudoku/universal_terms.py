"""Generate exact failure-supported terms for arbitrary affine products.

Input factors use predictive_compiler's frozenset convention. The result is
either a witness integer and no terms, or None and a list accepted by
rank_bridge.certify with phases=(). Every listed coefficient is one.
"""
from itertools import product

from bqp_experiment_v5 import bitlist
from predictive_compiler import ZERO
from .sudoku import insert


# Each digit is one of 0=00, 1=10, 2=01 (low bit of digit first).
# All 13 rows are independently checked in universal_terms_checks.py.
PARTS = (
    tuple("".join(p) for p in product("01", repeat=4)),
    tuple("0002 0022 0202 0222 1002 1022 1202 1222".split()),
    tuple("0012 0020 0112 0120 2012 2020 2112 2120".split()),
    tuple("0200 0201 0220 0221 2200 2201 2220 2221".split()),
    tuple("0121 0122 0211 0212 1121 1122 1211 1212".split()),
    tuple("2001 2002 2021 2022 2101 2102 2121 2122".split()),
    tuple("1020 1021 1220 1221 2010 2011 2210 2211".split()),
    tuple("1102 1112 1200 1210 2100 2110 2202 2212".split()),
    ("0021", "0102"), ("0210", "1012"), ("1120", "1201"),
    ("2000", "2111"), ("2222",),
)


def packed_word(digits):
    return sum(int(c) << (2*j) for j, c in enumerate(digits))


def equations(part):
    """Independent affine equations for the hull, as (mask, value)."""
    words = list(map(packed_word, part))
    pivots = {}
    for mask in range(1, 256):
        value = (words[0] & mask).bit_count() % 2
        if all((mask & word).bit_count() % 2 == value for word in words):
            if insert(pivots, mask) >= 0:
                yield mask, value


CUTS = tuple(tuple(equations(part)) for part in PARTS)


def pack(p, n):
    if any(x < 0 or x.bit_count() > 1 or x.bit_length() > n for x in p):
        raise ValueError("expected affine factor on the given bits")
    return int(0 in p) | (sum(p) << 1)


def unpack(row):
    return frozenset(bitlist(row >> 1)) | (frozenset([0]) if row & 1 else ZERO)


def reduce_form(row, pivots):
    for j in sorted(pivots, reverse=True):
        if row >> j & 1:
            row ^= pivots[j]
    return row


def point(pivots):
    """Find a point by setting nonpivot variables to zero."""
    x = 1
    for j in sorted(pivots):
        if (x & pivots[j]).bit_count() & 1:
            x |= 1 << j
    return x >> 1


def select(pairs, pivots):
    space = dict(pivots)
    chosen = []
    for i, (a, b) in enumerate(pairs):
        test = dict(space)
        if insert(test, a) > 0 and insert(test, b) > 0:
            chosen.append(i)
            space = test
            if len(chosen) == 4:
                break
    return chosen


def affine_product(a, b):
    if not a or not b:
        return 0
    if a == 1:
        return b
    if b == 1 or a == b:
        return a
    if a ^ b == 1:
        return 0
    raise ArithmeticError("uncovered factor pair")


def compile_system(n, factors):
    """Return (witness, terms). All branching is on affine constraints."""
    if n < 0:
        raise ValueError("negative bit count")
    pairs = tuple((pack(a, n), pack(b, n)) for a, b in factors)
    terms = []

    def emit(i, region):
        terms.append((i, ZERO, frozenset(map(unpack, region.values()))))

    stack = [{}]
    while stack:
        region = stack.pop()
        chosen = select(pairs, region)
        forms = [x for i in chosen for x in pairs[i]]
        # The first failed pair partitions the discarded words. Each
        # preceding pair passed either with a=0 or with (a,b)=(1,0).
        prefixes = [region]
        for i in chosen:
            a, b = pairs[i]
            new = []
            for parent in prefixes:
                emit(i, parent)
                left, right = dict(parent), dict(parent)
                insert(left, a)
                insert(right, a ^ 1)
                insert(right, b)
                new.extend([left, right])
            prefixes = new

        if len(chosen) == 4:
            for cut in CUTS:
                child = dict(region)
                for mask, value in cut:
                    row = value
                    for bit in bitlist(mask):
                        row ^= forms[bit.bit_length()-1]
                    if insert(child, row) <= 0:
                        raise ArithmeticError("dependent restriction")
                stack.append(child)
            continue

        # Maximal packing of at most three pairs. All other products
        # become affine on each fixed surviving tuple.
        for values in product((0, 1, 2), repeat=len(chosen)):
            child = dict(region)
            for j, value in enumerate(values):
                insert(child, forms[2*j] ^ (value & 1))
                insert(child, forms[2*j+1] ^ (value >> 1))
            for i, (a, b) in enumerate(pairs):
                h = affine_product(reduce_form(a, child), reduce_form(b, child))
                if h:
                    emit(i, child)
                    if h == 1:
                        break
                    insert(child, h)
            else:
                return point(child), []
    return None, terms
