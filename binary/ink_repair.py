"""Cover, predict, reveal and refine. No gradients, numeric fit or float kernels.

A pixel is bit (28*r+c). A sample set is also a bitset, indexed by source
page. A query is the product of one or two *visible* binary variables.
"""
from collections import Counter
from itertools import combinations
from math import gcd

if __package__:
    from .effect_rows import canonical
    from .ink_metrics import tally
else:
    from effect_rows import canonical
    from ink_metrics import tally


FULL = (1 << 784) - 1


def bits(word):
    if type(word) is not int or word < 0:
        raise ValueError('invalid bitset')
    while word:
        bit = word & -word
        yield bit
        word ^= bit


def columns(pages):
    """Transpose the original training examples, retaining their identities."""
    out = {}
    for i, page in enumerate(pages):
        if type(page) is not int or not 0 <= page <= FULL:
            raise ValueError('expected 28 by 28 integer bitmap')
        row = 1 << i
        for p in bits(page):
            out[p] = out.get(p, 0) | row
    return out


class RoleSignals:
    """Each flag tests a learned role of a fully visible neighboring piece.

    The first batch alone selects available roles. Spelling lists for the
    drafter extend to the complete training bank, never development images.
    """
    def __init__(self, masks, pages, roles):
        self.lookup = {}
        self.flags = {}
        self.sources = {}
        self.signals = {}
        self.roles = roles
        self.masks = masks
        self.unknown = 0
        for j, mask in enumerate(masks):
            codes = [p & mask for p in pages]
            mapping = {x: roles.role(j, x) for x in sorted(set(codes))}
            self.lookup[j] = mapping
            self.unknown += sum(mapping[v] < 0 for v in codes)
            n = len(pages)//2
            support = Counter(mapping[v] for v in codes[:n])
            keys = sorted((r for r in support if r >= 0 and support[r] < n),
                          key=lambda r: (-support[r]*(n-support[r]), r))
            for r in keys[:6]:
                flag = 1 << (784+len(self.flags))
                self.flags[j, r] = flag
                self.sources[flag] = mask
                self.signals[flag] = (j, [x for x in mapping if mapping[x] == r])

    def encode(self, page):
        return self.observation(page)[0]

    def observation(self, page):
        if type(page) is not int or not 0 <= page <= FULL:
            raise ValueError('invalid input bitmap')
        extended = page
        unavailable = 0
        for j, mapping in self.lookup.items():
            code = page & self.masks[j]
            r = mapping.get(code)
            if r is None:
                r = self.roles.role(j, code)
            if r >= 0:
                extended |= self.flags.get((j, r), 0)
            else:
                for flag, origin in self.sources.items():
                    if origin == self.masks[j]:
                        unavailable |= flag
        return extended, unavailable


def visible_questions(mask, union, cols, n, sources):
    # Geometry limits work. A data-dependent subset of the one-pixel ring
    # leaves room for four distant questions. Neither can read the hidden bits.
    near = 0
    for p in bits(mask):
        r, c = divmod(p.bit_length() - 1, 28)
        for x in range(max(0, r - 1), min(28, r + 2)):
            for y in range(max(0, c - 1), min(28, c + 2)):
                near |= 1 << (28*x + y)

    def separation(p):
        k = cols.get(p, 0).bit_count()
        return k * (n-k)

    free = union & ~mask
    local = sorted(bits(free & near), key=separation, reverse=True)[:20]
    far = sorted(bits(free & ~near), key=separation, reverse=True)[:4]
    role_bits = (flag for flag, src in sources.items()
                 if src & near and not src & mask and separation(flag))
    roles = sorted(role_bits, key=separation, reverse=True)[:12]
    return [(p, cols[p]) for p in roles + local + far if separation(p)]


def separator(old, new, outputs, questions):
    """Repeated distinguishing contrast, then product search.

    For a question to explain a mistake the direction of its effect on
    at least one disputed bit must recur on separate pages in both cohorts.
    The numerator ranks repeated contrasts, never votes for a pixel value.
    """
    target = [(p, y) for p, y in outputs if old & y and new & y
              and old & ~y and new & ~y]
    if not target:
        return None
    best = None
    merit, scale = 0, 1
    candidates = []

    def consider(q, column):
        nonlocal best, merit, scale
        b, d = old & column, new & column
        a, c = old ^ b, new ^ d
        if not (a and b and c and d):
            return
        # Sum only over output bits with the same sign of observed contrast.
        # Normalization accounts for unbalanced question buckets.
        weight = 0
        witness = None
        na, nb, nc, nd = a.bit_count(), b.bit_count(), c.bit_count(), d.bit_count()
        for pixel, y in target:
            left = na * (b & y).bit_count() - nb * (a & y).bit_count()
            right = nc * (d & y).bit_count() - nd * (c & y).bit_count()
            if left * right > 0:
                weight += left * right
                if witness is None:
                    witness = pixel, y, left
        divisor = (a | c).bit_count() * (b | d).bit_count()
        if weight * scale > merit * divisor:
            pixel, y, left = witness
            low, high = (y, ~y) if left < 0 else (~y, y)
            pages = [(v & -v).bit_length()-1 for v in
                     (a & low, b & high, c & low, d & high)]
            best = q, column, (pixel, int(left > 0), *pages), weight, divisor
            merit, scale = weight, divisor
        if q.bit_count() == 1:
            candidates.append((divisor, q, column))

    for q, column in questions:
        consider(q, column)
    # Generate a new product only after all available singles have failed
    # the repeated-contrast test. Bounded search cannot prove independence.
    if best is None:
        for (_, x, u), (_, y, v) in combinations(sorted(candidates, reverse=True)[:8], 2):
            consider(x | y, u & v)
    return best


def _learn(old, new, outputs, questions, depth, history):
    answer = separator(old, new, outputs, questions) if depth else None
    if answer is None:
        return None
    q, column, witness, weight, divisor = answer
    history.append([q, list(witness), weight, divisor, old.bit_count(), new.bit_count()])
    return (q, _learn(old & ~column, new & ~column, outputs, questions, depth-1, history),
            _learn(old & column, new & column, outputs, questions, depth-1, history))


def _query_column(q, cols):
    value = -1
    for bit in bits(q):
        value &= cols.get(bit, 0)
    return value


def _refine(tree, old, new, outputs, questions, cols, history, remaining,
            later, revoked, retried):
    if tree is None:
        # A formerly unanimous bit has no within-old conflict. Reopen that
        # decision on two disjoint groups of fresh reveals. A single page
        # invalidates a provisional promise, but cannot teach a new split.
        if new & revoked:
            mistakes = [(p, y) for p, y in outputs if not (old & y and old & ~y)]
            answer = separator(new & ~later, new & later, mistakes, questions)
            if answer is not None:
                q, gate, witness, weight, divisor = answer
                retried.append([q, list(witness), weight, divisor])
                return (q, _learn(old & ~gate, new & ~gate, outputs, questions,
                                  remaining-1, history),
                        _learn(old & gate, new & gate, outputs, questions,
                               remaining-1, history))
        return _learn(old, new, outputs, questions, remaining, history)
    q, no, yes = tree
    gate = _query_column(q, cols)
    return (q, _refine(no, old & ~gate, new & ~gate, outputs, questions,
                       cols, history, remaining-1, later, revoked, retried),
            _refine(yes, old & gate, new & gate, outputs, questions,
                    cols, history, remaining-1, later, revoked, retried))


def _freeze(mask, tree, cols, outcomes):
    """Canonical outcome rows share storage. Separate leaf totals are retained."""
    address, rows, support = {}, [], []
    common = []

    def visit(node, pool):
        if node is not None:
            q, no, yes = node
            if q & mask:
                raise ValueError('hidden pixel in a question')
            c = _query_column(q, cols)
            return [q, visit(no, pool & ~c), visit(yes, pool & c)]
        counts = Counter(outcomes[b.bit_length()-1] for b in bits(pool))
        if not counts:
            raise ValueError('empty history')
        row = canonical(counts)
        if row not in address:
            address[row] = len(rows)
            rows.append([[code, count] for code, count in row])
            all_ink, some_ink = mask, 0
            for code, _ in row:
                all_ink &= code
                some_ink |= code
            common.append([all_ink, mask & ~(some_ink ^ all_ink)])
        r = address[row]
        support.append([r, pool.bit_count()])
        return r

    tree = visit(tree, (1 << len(outcomes)) - 1)
    return dict(mask=mask, tree=tree, rows=rows, support=support, common=common)


def predict(record, visible):
    """Return only the intersection of allowed values, even with a unique mode."""
    return predict_at(record, visible)[0]


def predict_at(record, visible):
    if type(visible) is not int or visible < 0:
        raise ValueError('bad visible bitmap')
    visible &= ~record['mask']
    node = record['tree']
    while type(node) is list:
        q, no, yes = node
        node = yes if visible & q == q else no
    return tuple(record['common'][node]), node


def _permute(values, seed):
    # Deterministic, fixed-point-free cyclic reassignment of the entire hidden
    # spelling. No frequency changes. Do this separately in each training half.
    n = len(values)
    k = 1 + seed % (n-1)
    while gcd(k, n) != 1:
        k = k % (n-1) + 1
    return values[k:] + values[:k]


def _fit_piece(mask, union, cols, first_cols, pages, seed, scrambled, sources):
    half = len(pages) // 2
    observed = [p & mask for p in pages]
    if scrambled:
        observed = (_permute(observed[:half], seed)
                    + _permute(observed[half:], seed + 37))
    # The first teacher sees only the first batch. Its two internal folds
    # permit a shallow provisional rule before seeing any later page.
    initial = observed[:half]
    old = (1 << half) - 1
    new = ((1 << len(pages)) - 1) ^ old
    first = (1 << (half // 2)) - 1
    early_questions = visible_questions(mask, union, first_cols, half, sources)
    early_cols = columns(initial)
    initial_witnesses = []
    start = _learn(first, old ^ first, list(early_cols.items()), early_questions,
                   2, initial_witnesses)
    provisional = _freeze(mask, start, first_cols, initial)
    audit = Counter()
    commits = []
    options = [set(code for code, _ in row) for row in provisional['rows']]
    revoked = 0
    for i in range(half, len(pages)):
        # This prediction is frozen before the new hidden spelling is read.
        (ink, known), label = predict_at(provisional, pages[i] & ~mask)
        commits.append([label, ink, known])
        truth = observed[i]
        audit.update(tally(truth, mask, ink, known))
        if (truth ^ ink) & known:
            revoked |= 1 << i
        if truth not in options[label]:
            audit['unseen_spellings'] += 1

    # The frozen-structure control also receives every revealed outcome.
    frozen = _freeze(mask, start, cols, observed)
    more = []
    questions = visible_questions(mask, union, cols, len(pages), sources)
    outputs = list(columns(observed).items())
    later = new & ~((1 << (half + (len(pages) - half)//2)) - 1)
    retried = []
    final = _refine(start, old, new, outputs, questions, cols, more, 11,
                    later, revoked, retried)
    revised = _freeze(mask, final, cols, observed)
    audit.update(initial_questions=len(initial_witnesses), revisions=len(more) + len(retried),
                 contradicted_pages=revoked.bit_count(), reopened_splits=len(retried),
                 role_questions=sum(q > FULL for q, *_ in initial_witnesses + more + retried),
                 products=sum(q.bit_count() == 2 for q, *_ in initial_witnesses + more + retried),
                 leaves=len(revised['support']), distinct_rows=len(revised['rows']),
                 merges=len(revised['support']) - len(revised['rows']))
    return frozen, revised, audit, dict(initial=initial_witnesses, revision=more,
                                        reopened=retried,
                                        before=provisional, commitments=commits)


def fit(pages, pieces, roles, seed=153001):
    """One class. No validation pages, names, learned style counts or old scores."""
    if len(pages) < 8 or len(set(pages)) != len(pages):
        raise ValueError('need at least eight distinct training sources')
    if type(seed) is not int:
        raise ValueError('integer seed required')
    masks = []
    union = 0
    for piece in pieces:
        if (not piece or any(type(i) is not int or not 0 <= i < 784 for i in piece)
                or len(set(piece)) != len(piece)):
            raise ValueError('invalid piece')
        mask = sum(1 << i for i in piece)
        union |= mask
        masks.append(mask)
    if not masks or len(masks) != len(set(masks)):
        raise ValueError('empty or duplicate pieces')
    cols = columns(pages)
    first_cols = columns(pages[:len(pages)//2])
    signals = RoleSignals(masks, pages, roles)
    if signals.unknown:
        raise ValueError('a training spelling was absent from the original roles')
    extended = [signals.encode(p) for p in pages]
    for i, page in enumerate(extended):
        for flag in bits(page & ~FULL):
            cols[flag] = cols.get(flag, 0) | (1 << i)
            if i < len(pages)//2:
                first_cols[flag] = first_cols.get(flag, 0) | (1 << i)
    models = dict(frozen=[], repaired=[], scrambled=[], no_roles=[])
    totals = dict(repaired=Counter(), scrambled=Counter(), no_roles=Counter())
    traces = []
    for i, mask in enumerate(masks):
        for key in totals:
            before, after, audit, log = _fit_piece(
                mask, union, cols, first_cols, extended, seed + i*97,
                key == 'scrambled', {} if key == 'no_roles' else signals.sources)
            totals[key].update(audit)
            models[key].append(after)
            if key == 'repaired':
                models['frozen'].append(before)
                traces.append(log)
    return models, totals, traces, signals
