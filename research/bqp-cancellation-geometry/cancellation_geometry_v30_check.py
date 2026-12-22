"""Compare block certificates with exhaustive sign pairs in the original cubic phase."""
from collections import Counter
from functools import reduce
from operator import and_
from random import Random

from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v30_select import selector_certificates


def original_points(basis):
    """All inner or outer chart points in binary-index order."""
    points = [0]
    for vector in basis:
        points += [point ^ vector for point in points]
    return points


def oracle(phase, plan):
    """For each outer label, try every shift at every inner input directly."""
    inner = original_points(plan.inner_basis)
    outer = original_points(plan.outer_axes)
    valid, gaps = [], []
    for a in outer:
        signs = [1 - 2 * (sum(((a ^ x) & m) == m for m in phase) % 2)
                 for x in inner]
        gaps.append(sum(signs))
        valid.append(sum(1 << shift for shift in range(1, len(inner))
                         if all(sign == -signs[x ^ shift] for x, sign in enumerate(signs))))
    return valid, gaps


def check_phase(phase, n, space, counts, widths=None):
    plan = compile_stream(phase, n, space)
    valid, gaps = oracle(phase, plan)
    counts['phases'] += 1
    counts['signed_values'] += 1 << n
    single_block = None
    for h in (range(plan.k + 1) if widths is None else widths):
        fixed = selector_certificates(plan, h, allow_split=False)
        split = selector_certificates(plan, h)
        width = 1 << h
        for start in range(0, len(valid), width):
            high = start >> h
            members = valid[start:start+width]
            common = reduce(and_, members)
            options = []
            for axis in range(h):
                left = reduce(and_, (s for low, s in enumerate(members) if not low >> axis & 1))
                right = reduce(and_, (s for low, s in enumerate(members) if low >> axis & 1))
                if left and right:
                    options.append(axis)
            qualified = bool(common or options)
            assert (high in fixed) == bool(common), (phase, h, high, 'fixed')
            assert (high in split) == qualified, (phase, h, high, 'selector')
            for witnesses in (fixed, split):
                if high not in witnesses:
                    continue
                axis, z0, z1 = witnesses[high]
                if axis is None:
                    assert z0 == z1
                else:
                    assert witnesses is split and axis in options
                for low, allowed in enumerate(members):
                    shift = z1 if axis is not None and (low >> axis) & 1 else z0
                    assert 0 < shift < 1 << plan.d and (allowed >> shift) & 1
                    assert gaps[start + low] == 0
                    counts['witness_member_checks'] += 1
            all_zero = all(gap == 0 for gap in gaps[start:start+width])
            counts['block_comparisons'] += 1
            counts['all_zero_without_selector'] += int(all_zero and not qualified)
            counts['selector_only'] += int(qualified and not common)
            if width == len(valid):
                single_block = bool(common), qualified, all_zero
    return single_block


def fixtures(counts):
    x, y, a, b, c = (1 << i for i in range(5))
    # q=(1+a+ab)x+ay. Choosing x for a=0 and y for a=1 works.
    rotating = {x, x|a, x|a|b, y|a}
    assert check_phase(rotating, 4, (x, y), counts) == (False, True, True)
    # Shear the preceding chart by replacing a with a+x. An inner basis
    # vector now spans two ambient coordinates; the cube still cancels.
    sheared = {x|a, x|a|b, x|b, y|a, x|y}
    assert check_phase(sheared, 4, (x|a, y), counts) == (False, True, True)
    # Substitute a+b and b+c for the selectors in the preceding example.
    # Fixing any single coordinate still leaves all three linear forms.
    parity_selector = {x, x|a, x|a|b, x|a|c, x|b|c, y|a, y|b}
    assert check_phase(parity_selector, 5, (x, y), counts) == (False, False, True)
    # Each half gains a different one-dimensional radical. Their intersection is zero.
    x, y, z, a = (1 << i for i in range(4))
    changing_radical = {x|y, x|y|a, y|z|a, x, z}
    assert check_phase(changing_radical, 4, (x, y, z), counts) == (False, True, True)
    # The constant changes each sign while preserving every certificate.
    assert check_phase(changing_radical | {0}, 4, (x, y, z), counts) == (False, True, True)


def tests():
    counts = Counter()
    fixtures(counts)
    # Every allowed phase on three variables, for each split into inner and outer.
    for d in range(4):
        inner_mask = (1 << d) - 1
        terms = [m for m in range(8) if (m & inner_mask).bit_count() < 3]
        for code in range(1 << len(terms)):
            phase = [m for i, m in enumerate(terms) if code >> i & 1]
            check_phase(phase, 3, [1 << i for i in range(d)], counts)
    rng = Random(300614)
    for d in range(5):
        for k in range(5):
            n = d + k
            inner_mask = (1 << d) - 1
            terms = [m for m in range(1 << n) if m.bit_count() <= 3
                     and (m & inner_mask).bit_count() <= 2]
            for _ in range(8):
                phase = [m for m in terms if rng.randrange(4) == 0]
                check_phase(phase, n, [1 << i for i in range(d)], counts)
    for field, value in sorted(counts.items()):
        print(f'{field} = {value}')


if __name__ == '__main__':
    tests()
