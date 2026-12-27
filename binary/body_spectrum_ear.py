"""Integer stereo-to-displacement memory for a timed single-pendulum knock.

Supplied questions compare every magnitude rank between two channels. Sorting
discards time and phase, so rearranging samples does not change an answer.
The learned ranks maximize separation of observed displacement disagreements.
Identical empirical conditional laws share storage (docs/context.md, weights).
This is evidence on measured packets, not a certificate for unobserved sounds.
"""

from collections import Counter
from math import gcd
from operator import index


def _orders(wave):
    first, second = wave
    left, right = (sorted((abs(index(v)) for v in channel), reverse=True)
                   for channel in (first, second))
    if not left or len(left) != len(right):
        raise ValueError("expected two nonempty channels of equal length")
    return tuple((x > y) - (x < y) for x, y in zip(left, right)), bool(left[0] or right[0])


def _law(counts):
    scale = gcd(*counts.values())
    return tuple(sorted((ticks, count // scale) for ticks, count in counts.items()))


def _mode(law):
    peak = max(count for _, count in law)
    answers = [ticks for ticks, count in law if count == peak]
    return answers[0] if len(answers) == 1 else 0


def _disagreements(counts):
    """Number of ordered pairs of examples with different measured outcomes."""
    return sum(counts.values()) ** 2 - sum(n * n for n in counts.values())


class Ear:
    def __init__(self, width, labels, score, rows, witnesses):
        self.width = width
        self.total = Counter(labels)
        self.score = score
        self.witnesses = witnesses
        self.rows = {}
        classes = {}
        for key, counts in rows.items():
            law = _law(counts)
            self.rows[key] = (classes.setdefault(law, len(classes)), sum(counts.values()))
        self.laws = tuple(classes)

    def hear(self, wave, collapse=False):
        """Return ticks. Silence, no supported rank or tied answers abstain at 0."""
        order, audible = _orders(wave)
        if len(order) != self.width:
            raise ValueError("packet length changed")
        if not audible:
            return 0
        if collapse or not self.rows:
            return _mode(_law(self.total))
        matched = Counter()
        for rank in self.witnesses:
            row = self.rows.get((rank, order[rank]))
            if row is not None:
                matched[row[0]] += 1
        # Minimum rank disagreement, a supplied distance. These correlated
        # ranks describe one packet, so their count is not a confidence score.
        top = matched.most_common(2)
        if not top or (len(top) == 2 and top[0][1] == top[1][1]):
            return 0
        return _mode(self.laws[top[0][0]])

    def audit(self):
        """All row counts are recoverable from the class and retained support."""
        return dict(samples=sum(self.total.values()), candidates=self.width,
                    total_disagreements=_disagreements(self.total),
                    separated_disagreements=self.score,
                    selected_ranks=list(self.witnesses),
                    witnesses=[[rank, i, j] for rank, (i, j) in self.witnesses.items()],
                    rows=[[rank, order, group, support]
                          for (rank, order), (group, support) in self.rows.items()],
                    classes=[[list(pair) for pair in law] for law in self.laws],
                    pooled_counts=[list(pair) for pair in sorted(self.total.items())],
                    merged=len(self.rows) - len(self.laws))


def fit(sounds, delta):
    """Each sound has two integer channels. Labels are measured displacement ticks."""
    orders, ticks = [], []
    for wave, label in zip(sounds, delta, strict=True):
        order, _ = _orders(wave)
        orders.append(order)
        ticks.append(index(label))
    if not orders:
        raise ValueError("expected at least one sound")
    before = _disagreements(Counter(ticks))
    best, rows, witnesses = 0, {}, {}
    for rank, symbols in enumerate(zip(*orders, strict=True)):
        groups = {}
        for symbol, tick in zip(symbols, ticks):
            groups.setdefault(symbol, Counter())[tick] += 1
        if len({_law(c) for c in groups.values()}) < 2:
            continue
        score = before - sum(_disagreements(c) for c in groups.values())
        if score < best:
            continue
        if score > best:
            best, rows, witnesses = score, {}, {}
        rows.update({(rank, symbol): counts for symbol, counts in groups.items()})
        witnesses[rank] = next((i, j) for i in range(len(ticks)) for j in range(i)
                               if symbols[i] != symbols[j] and ticks[i] != ticks[j])
    return Ear(len(orders[0]), ticks, best, rows, witnesses)
