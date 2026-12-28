"""Anonymous integer learners for 157. The caller owns all reads and budgets.

Set bit i means sign -1. A model stores a support mask and eight times
the product coefficient. A repair appends a condition bit and its two rows.
The optional trace is for the experiment log and is never used to predict.
"""


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _half(mask):
    """Lower half in increasing public address order, rounded down."""
    it = _bits(mask)
    return sum(next(it) for _ in range(mask.bit_count() // 2))


def bisect_change(read, x, y, xval, yval, trace=None):
    """Keep unequal endpoints. Values may be integer readings or whole bags."""
    if x == y or xval == yval:
        raise ValueError("a distinguishing pair is required")
    while (x ^ y).bit_count() > 1:
        mid = x ^ _half(x ^ y)
        value = read(mid)
        left = xval != value
        if trace is not None:
            step = dict(event="bisect", x=x, mid=mid, y=y, take_left=left)
            if type(value) is int:
                step["values"] = [xval, value, yval]
            trace.append(step)
        if left:
            y, yval = mid, value
        else:
            x, xval = mid, value
    return x, y, xval, yval


def _sign(x, support):
    return 1 - 2 * ((x & support).bit_count() & 1)


def _corners(x, bins):
    a, b, c = bins
    return (x, x ^ a, x ^ b, x ^ a ^ b,
            x ^ c, x ^ a ^ c, x ^ b ^ c, x ^ a ^ b ^ c)


def _contrast(f):
    return f[7] - f[3] - f[5] - f[6] + f[1] + f[2] + f[4] - f[0]


def _cube(read, x, bins):
    return [read(z) for z in _corners(x, bins)]


def _meter(read, triple):
    if triple.bit_count() != 3:
        raise ValueError("singleton contrast requires a triple")
    bins = tuple(_bits(triple))
    return lambda x: _contrast(_cube(read, x, bins))


def _locate(read, x, bins, values, trace):
    """Reuse both boundary faces. Split A fully, then B, then C."""
    for axis in range(3):
        side = 1 << axis
        while bins[axis].bit_count() > 1:
            lo = _half(bins[axis])
            hi = bins[axis] ^ lo
            left, right = values.copy(), values.copy()
            for j, z in enumerate(_corners(x, bins)):
                if not j & side:
                    left[j | side] = right[j] = read(z ^ lo)
            dl, dr = _contrast(left), _contrast(right)
            if dl + dr != _contrast(values) or not (dl or dr):
                raise ArithmeticError("inconsistent split")
            take_left = abs(dl) >= abs(dr)
            if trace is not None:
                trace.append(dict(event="split", x=x, bins=bins.copy(),
                                  readings=values, axis=axis, lo=lo, hi=hi,
                                  middle=[right[j] for j in range(8) if not j & side],
                                  D=_contrast(values), D_left=dl, D_right=dr,
                                  take_left=take_left))
            if take_left:
                bins[axis], values = lo, left
            else:
                x ^= lo
                bins[axis], values = hi, right
    return x, sum(bins), _contrast(values)


def _extend(d, read, rng, x, value, known, trace):
    free = ((1 << d) - 1) ^ known
    for _ in range(16):
        y = x ^ (rng.getrandbits(d) & free)
        other = read(y)
        if trace is not None:
            trace.append(dict(event="subset", x=x, y=y, H=value, H_other=other))
        if value != other:
            return bisect_change(read, x, y, value, other, trace)
    return None


def _groups(d, read, rng, unknown, trace):
    for _ in range(64 if unknown else 32):
        x = rng.getrandbits(d)
        bins = [0, 0, 0, 0]
        for i in range(d):
            bins[rng.randrange(4 if unknown else 3)] |= 1 << i
        bins.pop()  # any fourth color is parked
        values = _cube(read, x, bins)
        if trace is not None:
            trace.append(dict(event="probe", x=x, bins=bins.copy(),
                              readings=values, D=_contrast(values)))
        if not _contrast(values):
            continue
        x, support, h = _locate(read, x, bins, values, trace)
        if trace is not None:
            trace.append(dict(event="isolated", x=x, support=support, H=h))
        if unknown:
            # Keep the same three cube axes and the actual surviving base.
            # Their final contrast is already the reference reading.
            meter = _meter(read, support)
            while True:
                pair = _extend(d, meter, rng, x, h, support, trace)
                if pair is None:
                    break
                support |= pair[0] ^ pair[1]
        return support, -h * _sign(x, support)
    return 0, 0


def _measure(read, x, support, trace):
    h = _meter(read, support)(x)
    if trace is not None:
        trace.append(dict(event="measure", x=x, support=support, H=h))
    # Preserve an attempted address even if the measured coefficient is zero.
    return support, -h * _sign(x, support)


def oracle(d, read, support):
    """Supplied-address control. Only the calibration cube is measured."""
    if not 0 < support < 1 << d:
        raise ValueError("invalid support")
    return _measure(read, 0, support, None)


def _control(d, read, rng, arm, trace):
    x = rng.getrandbits(d)
    if arm == "random":
        chosen = sum(1 << i for i in rng.sample(range(d), 3))
        return _measure(read, x, chosen, trace)

    # Charge even repeated logical requests here. Reserve eight final reads.
    remaining = 8 * 32 + 12 * (d - 1).bit_length() - 8

    def probe(z):
        nonlocal remaining
        remaining -= 1
        return read(z)

    base = probe(x)
    if arm == "scan":
        order = list(range(d))
        rng.shuffle(order)
        changes = [(1 << i, abs(probe(x ^ (1 << i)) - base))
                   for i in order[:remaining]]
        # Stable order makes scan ties follow the random acquisition order.
        changes.sort(key=lambda pair: pair[1], reverse=True)
        chosen = sum(bit for bit, _ in changes[:3])
    else:
        chosen = 0
        while chosen.bit_count() < 3 and remaining:
            y = x ^ (rng.getrandbits(d) & ~chosen)
            other = probe(y)
            if other == base:
                continue
            # Do not start a bisection that could exceed the reserve.
            if ((x ^ y).bit_count() - 1).bit_length() > remaining:
                continue
            u, v, _, _ = bisect_change(probe, x, y, base, other, trace)
            chosen |= u ^ v
        if chosen.bit_count() != 3:
            return 0, 0
    return _measure(read, x, chosen, trace)


def fit(d, read, rng, arm, trace=None):
    """Acquire one product. (0, 0) is abstention, not a completeness claim."""
    if d < 3:
        raise ValueError("need at least three addresses")
    if arm == "zero":
        return 0, 0
    if arm in ("scan", "raw", "random"):
        return _control(d, read, rng, arm, trace)
    if arm in ("groups", "unknown"):
        return _groups(d, read, rng, arm == "unknown", trace)
    raise ValueError("unknown arm")


def repair(d, read, rng, model, trace=None):
    """Keep the original law. A nonzero condition mask selects two new rows."""
    triple, n = model
    unchanged = (triple, n, 0, n, n)
    if triple.bit_count() != 3 or not n:
        return unchanged
    x = rng.getrandbits(d)
    old = predict(model, x, tuple(_bits(triple)))
    meter = _meter(read, triple)
    h = meter(x)
    if trace is not None:
        trace.append(dict(event="revision", x=x, prediction=old, observed=h))
    pair = _extend(d, meter, rng, x, h, triple, trace)
    if pair is None:
        return unchanged
    u, v, hu, hv = pair
    bit = u ^ v
    if u & bit:
        u, v, hu, hv = v, u, hv, hu
    if trace is not None:
        trace.append(dict(event="condition", bit=bit, unset=u, set=v,
                          H_unset=hu, H_set=hv))
    return triple, n, bit, -hu * _sign(u, triple), -hv * _sign(v, triple)


def _term(support, n, x, masks):
    if all((support & group).bit_count() & 1 for group in masks):
        return -n * _sign(x, support)
    return 0


def predict(model, x, masks):
    """Pure signed cube prediction. No history, test index, or meter."""
    support, n = model[:2]
    if len(model) == 2 or not model[2]:
        return _term(support, n, x, masks)
    bit, unset, active = model[2:]
    if not any(bit & group for group in masks):
        return _term(support, active if x & bit else unset, x, masks)
    # A wrongly selected condition could be unparked. Evaluate the two-row
    # law itself, preserving half-integers until the final division.
    twice = (_term(support, unset + active, x, masks)
             + _term(support ^ bit, unset - active, x, masks))
    result, remainder = divmod(twice, 2)
    if remainder:
        raise ArithmeticError("nonintegral cube prediction")
    return result


def checks():
    """Small deterministic unit fixtures, disjoint from all scored tasks."""
    from random import Random

    d, t, b = 13, 0b100100001, 1 << 10
    depth = (d - 1).bit_length()
    cap = 8 * 32 + 12 * depth
    calls = []
    checked = 0

    def check(ok):
        nonlocal checked
        if not ok:
            raise AssertionError("meter check failed at index " + str(checked))
        checked += 1

    def signal(x, mask):
        product = 1
        for i in range(d):
            if x & mask & (1 << i):
                product = -product
        return product

    def fixture(mask, revised=False):
        def read(x):
            if not 0 <= x < (1 << d):
                raise AssertionError("out of range")
            calls.append(x)
            c = 5 if revised and x & b else -3
            return c * signal(x, mask) + 997 * signal(x, 6) + 17 * signal(x, 8)
        return read

    base = fixture(t)
    trace = []
    model = fit(d, base, Random(11), "groups", trace)
    check(model == (t, -24) and len(calls) <= cap)
    check(any(step.get("take_left") is False for step in trace))
    check(oracle(d, base, t) == model)
    calls.clear()
    newer = fixture(t, True)
    revised = repair(d, newer, Random(13), model)
    check(revised == (t, -24, b, -24, 40))
    check(len(calls) <= 8 * (1 + 16 + depth))
    for x in (0, b, t, t | b):
        check(predict(revised, x, (1, 32, 256)) == -(40 if x & b else -24) * signal(x, t))
        check(predict(model, x, (33, 2, 256)) == 0)
    check(repair(d, base, Random(15), model) == (t, -24, 0, -24, -24))

    for k in (3, 4, 7, 12):
        mask = ((1 << k) - 1) << 1
        calls.clear()
        check(fit(d, fixture(mask), Random(k), "unknown") == (mask, -24))
        check(len(calls) <= 8 * 64 + 12 * depth + 8 * ((k - 3) * (16 + depth) + 16))
    for arm in ("scan", "raw", "random", "zero", "groups"):
        calls.clear()
        guess = fit(d, fixture(0), Random(21), arm)
        check(guess[1] == 0 and len(calls) <= cap)
        if arm in ("scan", "raw"):
            check(fit(d, lambda x: signal(x, t), Random(22), arm) == (t, 8))
    bag = lambda x: {(1, 0): 1 + (x & b)}
    u, v, left, right = bisect_change(bag, 0, 8191, bag(0), bag(8191), [])
    check(u ^ v == b and left != right)
    return checked
