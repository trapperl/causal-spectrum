"""Draw from blank under all measured piece relations, using integer sets.

Each token is a leaf path and one supported spelling. Pruning a token never
changes the saved model. Agreement is a logical consequence of the residual
tables, not a prediction of quality. A complete solution may copy a sketch.
"""
from hashlib import sha256


_PHYSICAL = (1 << 784) - 1


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _pixel_mask(mask):
    return type(mask) is int and 0 < mask < 1 << 784


def _extend(records, signals):
    """Attach role flags to exactly those spellings that emit them.

    Compact arbitrary external flag indices before building the solver's
    bitsets. No unused gap in the external numbering is searched or drawn.
    """
    if not isinstance(signals, dict) or len(signals) > 16384:
        raise ValueError('expected a bounded role dictionary')
    masks = [r['mask'] for r in records]
    emitted = [{} for _ in records]
    flags = {}
    for j, (external, source) in enumerate(signals.items()):
        i, values = source
        if (type(external) is not int or external <= _PHYSICAL
                or external.bit_count() != 1 or type(i) is not int
                or not 0 <= i < len(records)):
            raise ValueError('invalid role bit or source')
        bit = 1 << (784 + j)
        flags[external] = (i, bit)
        masks[i] |= bit
        for code in values:
            if type(code) is not int or code < 0 or code & ~records[i]['mask']:
                raise ValueError('role code outside its source')
            emitted[i][code] = emitted[i].get(code, 0) | bit

    def remap(node, target):
        if type(node) is int:
            return node
        q, no, yes = node
        if type(q) is not int or q <= 0 or q.bit_count() > 2:
            raise ValueError('invalid question')
        key = q & _PHYSICAL
        for bit in _bits(q & ~_PHYSICAL):
            if bit not in flags:
                raise ValueError('missing role definition')
            i, dense = flags[bit]
            if target & records[i]['mask']:
                raise ValueError('role exposes the hidden piece')
            key |= dense
        return key, remap(no, target), remap(yes, target)

    out = []
    for i, record in enumerate(records):
        rows = []
        for row in record['rows']:
            entries = []
            for code, weight in row:
                if type(code) is not int or code < 0 or code & ~record['mask']:
                    raise ValueError('expected a physical spelling')
                entries.append((code | emitted[i].get(code, 0), weight))
            rows.append(entries)
        out.append(dict(mask=masks[i], tree=remap(record['tree'], record['mask']),
                        rows=rows))
    return out, [(r['mask'], m) for r, m in zip(records, emitted) if m]


class _Relation:
    """Compile path tests and outputs into token rejection bitmaps."""

    def __init__(self, record, cover):
        self.mask = record['mask']
        self.rows = []
        for entries in record['rows']:
            row = {}
            for code, mass in entries:
                if (type(code) is not int or code < 0 or code & ~self.mask
                        or type(mass) is not int or mass < 1 or code in row):
                    raise ValueError('invalid spelling or multiplicity')
                row[code] = mass
            if not row:
                raise ValueError('empty spelling row')
            self.rows.append(row)

        # Black and white block *assignments* of that color for these tokens.
        black, white, pair = {}, {}, {}
        ink = {b: 0 for b in _bits(self.mask)}
        planes = []
        count = 0

        def compile_path(node):
            nonlocal count
            start = count
            if type(node) is int:
                if not 0 <= node < len(self.rows):
                    raise ValueError('missing leaf')
                for code, mass in self.rows[node].items():
                    token = 1 << count
                    count += 1
                    for b in _bits(code):
                        ink[b] |= token
                    while len(planes) < mass.bit_length():
                        planes.append(0)
                    for b in _bits(mass):
                        planes[b.bit_length() - 1] |= token
                return node
            q, no, yes = node
            if (type(q) is not int or q <= 0 or q.bit_count() > 2
                    or q & self.mask or q & ~cover):
                raise ValueError('probe must use one or two visible coordinates')
            left = compile_path(no)
            mid = count
            right = compile_path(yes)
            # A true conjunction requires every bit. A false one rejects
            # precisely the assignment in which both bits are black.
            for b in _bits(q):
                white[b] = white.get(b, 0) | ((1 << count) - (1 << mid))
            blocked = black if q.bit_count() == 1 else pair
            blocked[q] = blocked.get(q, 0) | ((1 << mid) - (1 << start))
            return q, left, right

        self.tree = compile_path(record['tree'])
        self.all = (1 << count) - 1
        for bit, tokens in ink.items():
            white[bit] = tokens
            black[bit] = self.all ^ tokens
        self.options = list(ink.items())
        self.planes = planes
        self.pairs = list(pair.items())
        self.fields = [(bit, white[bit], black.get(bit, 0)) for bit in white]

    def accepts(self, image):
        # Independent of token filtering and branch order.
        node = self.tree
        while type(node) is not int:
            q, no, yes = node
            node = yes if image & q == q else no
        return image & self.mask in self.rows[node]

    def mass(self, tokens):
        return sum((tokens & plane).bit_count() << i for i, plane in enumerate(self.planes))


def _pick(n, seed, trial):
    # Exact integer sampling by rejection. Only orders the branches.
    bits = (n - 1).bit_length()
    width = (bits + 7) // 8
    prefix = f'ink-draft/1 {seed} {trial} '.encode()
    step = 0
    while True:
        buf = bytearray()
        while len(buf) < width:
            buf.extend(sha256(prefix + str(step).encode()).digest())
            step += 1
        number = int.from_bytes(buf[:width], 'little') & ((1 << bits) - 1)
        if number < n:
            return number


class Drafter:
    """Search over the union of piece supports. Outside pixels remain unknown."""

    def __init__(self, records, *, signals=None):
        records = list(records)
        if not records or any(not _pixel_mask(r['mask']) for r in records):
            raise ValueError('need nonempty 28 by 28 piece masks')
        self.cover = 0
        for r in records:
            self.cover |= r['mask']
        self._emitted = []
        if signals is not None:
            records, self._emitted = _extend(records, signals)
        self._space = 0
        for r in records:
            self._space |= r['mask']
        self.parts = [_Relation(r, self._space) for r in records]
        self.watch = {b: [] for b in _bits(self._space)}
        for i, p in enumerate(self.parts):
            coupled = {}
            for q, rejects in p.pairs:
                for b in _bits(q):
                    coupled.setdefault(b, []).append((q, rejects))
            for b, white, black in p.fields:
                self.watch[b].append((i, white, black, coupled.get(b, ())))

    def valid(self, image):
        if type(image) is not int or image < 0 or image & ~self.cover:
            return False
        page = image
        for mask, codes in self._emitted:
            page |= codes.get(image & mask, 0)
        return all(p.accepts(page) for p in self.parts)

    def _propagate(self, prior, bit, color):
        # Each stack entry owns its domains. Copies reuse immutable integers.
        if prior is None:
            known = image = 0
            domains = [p.all for p in self.parts]
            picks = [None] * len(domains)
            changed = set(range(len(domains)))
        else:
            known, image, domains, picks = prior
            domains, picks = domains.copy(), picks.copy()
            changed = set()
        black, white = color, bit ^ color
        while changed or black or white:
            if black & white:
                return None
            added = black | white
            known |= added
            image |= black
            for b in _bits(added):
                for i, if_white, if_black, pairs in self.watch[b]:
                    reject = if_white
                    if b & black:
                        reject = if_black
                        for q, blocked in pairs:
                            if q & image == q:
                                reject |= blocked
                        if pairs:
                            changed.add(i)
                    if domains[i] & reject:
                        domains[i] &= ~reject
                        if not domains[i]:
                            return None
                        changed.add(i)

            black = white = 0
            for i in changed:
                p, alive = self.parts[i], domains[i]
                for b, if_white, if_black in p.fields:
                    if known & b:
                        continue
                    if alive & if_white == alive:
                        black |= b
                    if alive & if_black == alive:
                        white |= b
                for q, blocked in p.pairs:
                    if alive & blocked == alive and (q & image):
                        white |= q & ~known

                # Work first on a piece with the fewest remaining tokens.
                # Within that tier rank questions by distinguished ordered
                # pairs n² - n0² - n1² = 2 n0 n1. No tally chooses ink.
                n = alive.bit_count()
                best = ()
                for b, ones in p.options:
                    if not known & b:
                        k = (alive & ones).bit_count()
                        score = 2 * k * (n - k)
                        if score and (not best or score > best[1]):
                            best = (-n, score, b, i, ones)
                picks[i] = best
            changed.clear()
        return known, image, domains, picks

    def draw(self, seed, budget=4096):
        """Return an entirely checked page or None. Budget counts branch trials.

        'forced' counts assigned physical pixels on the successful path only.
        'flag_branches' counts virtual trials if role flags are present.
        'backtracks' counts rejected branches. Exhaustion is not infeasibility.
        """
        if type(seed) is not int or type(budget) is not int or budget < 0:
            raise ValueError('expected integer seed and nonnegative trial budget')
        stats = dict(branches=0, backtracks=0, forced=0, exhausted=0)
        if self._space != self.cover:
            stats['flag_branches'] = 0
        stack = [(None, 0, 0, 0)]
        while stack:
            prior, bit, color, depth = stack.pop()
            if bit:
                if stats['branches'] >= budget:
                    stats['exhausted'] = 1
                    break
                stats['branches'] += 1
                if bit > _PHYSICAL:
                    stats['flag_branches'] += 1
            state = self._propagate(prior, bit, color)
            if state is None:
                stats['backtracks'] += 1
                continue
            known, image, domains, picks = state
            if known == self._space:
                image &= self.cover
                if not self.valid(image):
                    raise AssertionError('completed page violates a learned relation')
                stats['forced'] = self.cover.bit_count() - depth
                return image, stats
            question = max(picks)
            if not question:
                raise AssertionError('unassigned bit after reaching agreement')
            _, _, b, i, ones = question
            p, alive = self.parts[i], domains[i]
            # Multiplicities order the two feasible hypotheses. A failed
            # branch is rolled back. Neither branch is treated as evidence.
            ticket = _pick(p.mass(alive), seed, stats['branches'])
            first = b if ticket < p.mass(alive & ones) else 0
            depth += int(b <= _PHYSICAL)
            stack.append((state, b, b ^ first, depth))
            stack.append((state, b, first, depth))
        return None, stats
