"""127. Exhaust the graph criterion without using the learner, solver or simulator."""
from collections import Counter, defaultdict
from itertools import combinations, product
import json


def criterion(n, shifts, sources):
    """A multigraph component with v vertices needs v-1 edges and ≤1 blocked vertex."""
    occupied = set(sources)
    incident = defaultdict(list)
    for i in sources:
        a, b = [(i+d) % n for d in shifts]
        incident[a].append(b)
        incident[b].append(a)
    unseen = set(incident)
    while unseen:
        vertices = [unseen.pop()]
        degree = 0
        for v in vertices:
            degree += len(incident[v])
            for u in incident[v]:
                if u in unseen:
                    unseen.remove(u)
                    vertices.append(u)
        if degree != 2*(len(vertices)-1) or len(occupied.intersection(vertices)) > 1:
            return False
    return True


def response(n, shifts, sources, labels):
    """Return the entire final board, including departures and rejected proposals."""
    board = set(sources)
    proposals = defaultdict(list)
    for i in sources:
        dest = (i+shifts[(labels >> i) & 1]) % n
        if dest not in board:
            proposals[dest].append(i)
    for dest, senders in proposals.items():
        if len(senders) == 1:
            board.remove(senders[0])
            board.add(dest)
    return sum(1 << i for i in board)


def subsets(mask):
    part = mask
    while True:
        yield part
        if not part:
            return
        part = (part-1) & mask


def _single(n, shifts, occupied, counts):
    sources = [i for i in range(n) if occupied >> i & 1]
    replies = {bits: response(n, shifts, sources, bits) for bits in subsets(occupied)}
    injective = len(set(replies.values())) == len(replies)
    if criterion(n, shifts, sources) != injective:
        raise ValueError('Panel counterexample', n, shifts, sources)
    counts['panels'] += 1
    counts['assignments'] += len(replies)
    counts['injective'] += int(injective)
    return injective, replies


def _joint(n, table, counts):
    """Exhaust F+1 schedules with an anchor and both shared and flipped labels."""
    for anchor in range(n):
        mark = 1 << anchor
        others = [i for i in range(n) if i != anchor]
        for groups in product((0, 1, 2), repeat=n-1):
            left, right = [mark+sum(1 << i for i, j in zip(others, groups, strict=True) if j == k)
                           for k in (1, 2)]
            free = left | right
            for (ok0, r0), (ok1, r1) in product(table[left], table[right]):
                # Each bit of x selects the first command's option at one free site.
                # The global flip in the second command is either off or on.
                seen = {(r0[x & left], r1[(x ^ flip) & right])
                        for x in subsets(free) for flip in (0, free)}
                size = 2 << free.bit_count()
                success = len(seen) == size
                if success != (ok0 and ok1):
                    raise ValueError('Joint counterexample', n, left, right)
                counts['schedules'] += 1
                counts['maps'] += size
                counts['recoverable'] += int(success)


def check():
    """Nonzero unordered shifts suffice because both labelings are exercised."""
    single, joint = Counter(), Counter()
    for n in range(3, 9):
        pairs = list(combinations(range(1, n), 2))
        table = [[_single(n, pair, mask, single) for pair in pairs] for mask in range(1 << n)]
        if n <= 5:
            _joint(n, table, joint)
    stripes = 0
    for p, q in combinations([i for i in range(-6, 7) if i], 2):
        width = (q-p) & -(q-p)
        for bit in (0, 1):
            sites = [i for i in range(48) if (i//width) % 2 == bit]
            if not criterion(48, (p, q), sites):
                raise ValueError('Stripe counterexample', p, q, bit)
        stripes += 1
    return dict(one_board=dict(single), two_boards=dict(joint), stripe_pairs=stripes)


if __name__ == '__main__':
    print(json.dumps(check(), sort_keys=True, separators=(',', ':')))
