"""Independent binary-outcome fixtures for the V1 shared-context operator.

Each donor records multiplicities of outcomes 0 and 1 for one byte pattern.
Original IDs are global across sources. Exclude all child originals before
forming the bank. Only listed sources at the requested action are compatible.
All other acquisition conditions are identical in these fixtures.

The 70 masks of weight four each contribute 1/70, even when two masked
values coincide. An empty mask bucket contributes the normalized base row.
The resulting parent supplies eight counts to the local child. Both output
rows use reduced [numerator, denominator] pairs in outcome order.
"""

from fractions import Fraction


def _reference(request):
    bank = [d for d in request["donors"]
            if d["original"] not in request["child_ids"]
            and d["source"] in request["sources"]
            and d["action"] == request["action"]]
    # Evaluate each view directly on the observed outcomes. This bypasses
    # building M and W: donor multiplicity times its normalized row reduces
    # to its outcome counts in each matching bucket.
    base = request["base"]
    fallback = Fraction(base[0], sum(base))
    total = Fraction(0)
    empty = 0
    for mask in range(256):
        if mask.bit_count() != 4:
            continue
        hits = [d["counts"] for d in bank
                if (d["pattern"] ^ request["pattern"]) & mask == 0]
        weight = sum(sum(row) for row in hits)
        if weight:
            total += Fraction(sum(row[0] for row in hits), weight)
        else:
            total += fallback
            empty += 1
    parent = total / 70
    child = request["child"]
    forecast = (child[0] + 8 * parent) / (sum(child) + 8)

    def row(p):
        return [[x.numerator, x.denominator] for x in (p, 1 - p)]

    return dict(empty_views=empty, parent=row(parent), forecast=row(forecast))


def cases():
    """Return public (request, expected) pairs with independent hand checks."""
    def donor(original, pattern, counts, source="rig", action=2):
        return dict(original=original, source=source, action=action,
                    pattern=pattern, counts=counts)

    result = []

    def check(pattern, base, child, donors, empty, p, q):
        request = dict(op="context", pattern=pattern, base=base, child=child,
                       child_ids=[10, 11], sources=["rig", "pen"], action=2,
                       donors=donors)
        actual = _reference(request)
        expected = dict(empty_views=empty, parent=p, forecast=q)
        if actual != expected:
            raise ArithmeticError(f"context case {len(result)}: {actual} != {expected}")
        result.append((request, expected))

    # 35 masks see only zero, 35 see a 3:1 mix. Check both split and
    # aggregated multiplicities. Neither a source nor an episode gets a vote.
    for zeros in ([donor(1, 0, [3, 0])],
                  [donor(1, 0, [1, 0]), donor(2, 0, [2, 0], "pen")]):
        check(0, [1, 1], [1, 2], zeros + [donor(3, 1, [0, 1])],
              0, [[7, 8], [1, 8]], [[8, 11], [3, 11]])

    # The two patterns differ at the ends. C(6,4)=15 views give 1/3
    # to outcome 0. The other 55 must give 3/4, including after exclusions.
    decoys = [donor(10, 201, [90, 0]), donor(11, 201, [90, 0], "pen"),
              donor(4, 201, [90, 0], "other"), donor(5, 201, [90, 0], action=1)]
    check(201, [3, 1], [2, 1], [donor(1, 201 ^ 129, [1, 2])] + decoys,
          55, [[37, 56], [19, 56]], [[51, 77], [26, 77]])

    # 20 masks see each donor alone, 15 see both (1/4), 15 neither (2/3).
    check(0, [2, 1], [0, 3], [donor(1, 1, [1, 0]), donor(2, 2, [0, 3])],
          15, [[27, 56], [29, 56]], [[27, 77], [50, 77]])

    # A five-bit difference leaves no matching view. No child evidence either.
    check(201, [2, 3], [0, 0], [donor(3, 201 ^ 31, [1, 0])] + decoys,
          70, [[2, 5], [3, 5]], [[2, 5], [3, 5]])
    return result
