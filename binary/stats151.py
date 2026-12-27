"""Aggregate a locked, unpaired 151 session. Never emit keys or individual answers."""

from math import comb, sqrt


ANIMALS = "bird cat dog frog horse elephant fish giraffe rabbit butterfly".split()
PER_ANIMAL = {"original": 4, "human": 3, "map": 3}


def _wilson(k, n):
    """Descriptive 95% Wilson interval for a single rate."""
    z = 1.959963984540054
    center = k + z*z/2
    half = z*sqrt(k*(n-k)/n + z*z/4)
    return [0.0 if not k else (center-half)/(n+z*z),
            1.0 if k == n else (center+half)/(n+z*z)]


def _reader(rows, index):
    n = len(rows)
    correct = sum(row[index] == row[0] for row in rows)
    clean = sum(row[index] == row[0] and not row[3] for row in rows)
    return dict(correct=correct, abstentions=sum(row[index] == -1 for row in rows),
                accuracy=correct/n, wilson95=_wilson(correct, n),
                clean_correct=clean, clean_accuracy=clean/n)


def _row(rows):
    """Agreement on labels and disagreement on correctness are distinct."""
    owner, judge = _reader(rows, 1), _reader(rows, 2)
    both_right = sum(o == j == y for y, o, j, _ in rows)
    named = sum(o >= 0 and j >= 0 for _, o, j, _ in rows)
    same_named = sum(o == j >= 0 for _, o, j, _ in rows)
    abstained = sum(o == j == -1 for _, o, j, _ in rows)
    same = same_named+abstained
    agreement = dict(same=same, rate=same/len(rows), both_named=named,
                     same_named=same_named, rate_named=same_named/named if named else None,
                     both_correct=both_right, owner_only_correct=owner["correct"]-both_right,
                     judge_only_correct=judge["correct"]-both_right,
                     neither_correct=len(rows)-owner["correct"]-judge["correct"]+both_right,
                     both_abstained=abstained, owner_only_named=judge["abstentions"]-abstained,
                     judge_only_named=owner["abstentions"]-abstained)
    return dict(cards=len(rows), near=sum(row[3] for row in rows), owner=owner,
                judge=judge, agreement=agreement)


def conditional(by_animal, first, second, per_animal):
    """Two-sided, first-minus-second test conditional on each animal's total.

    Each source has a fixed number of cards per animal. weights[k] counts
    all allocations with a total of k correct answers in the first source.
    """
    a, b = per_animal[first], per_animal[second]
    weights = {0: 1}
    x = y = 0
    for row in by_animal.values():
        u = row[first]["owner"]["correct"]
        v = row[second]["owner"]["correct"]
        x += u
        y += v
        t = u+v
        updated = {}
        for k in range(max(0, t-b), min(a, t)+1):
            count = comb(a, k)*comb(b, t-k)
            for old, ways in weights.items():
                updated[old+k] = updated.get(old+k, 0) + ways*count
        weights = updated
    # Common denominator for the rate gap is a*b times the animal count.
    observed = b*x-a*y
    tail = sum(ways for k, ways in weights.items()
               if abs((a+b)*k-a*(x+y)) >= abs(observed))
    total = sum(weights.values())
    detectable = 20*tail <= total
    decision = "inconclusive"
    if detectable:
        decision = (first if observed > 0 else second)+"_higher"
    return dict(gap_pp=100*observed/(a*b*len(by_animal)), p=tail/total,
                detectable=detectable, decision=decision)


def aggregate(cards, answers, per_animal, first, second):
    """Validate the private key and locked labels, then return summary counts only.

    The caller must check the durable session lock before providing either list.
    Integer labels use 146's class order. -1 is an abstention and always a miss.
    """
    total = len(ANIMALS)*sum(per_animal.values())
    if type(cards) is not list or type(answers) is not list or len(cards) != total or len(answers) != total:
        raise ValueError(f"Expected one complete {total}-card session")
    groups = {animal: {key: [] for key in per_animal} for animal in ANIMALS}
    for card, answer in zip(cards, answers, strict=True):
        if type(card) is not dict:
            raise ValueError("Invalid card")
        source = card.get("source")
        y, judge, near = card.get("animal"), card.get("judge"), card.get("near")
        if (type(source) is not str or source not in per_animal
                or type(y) is not int or not 0 <= y < len(ANIMALS)
                or type(near) is not bool
                or any(type(v) is not int or not -1 <= v < len(ANIMALS) for v in (answer, judge))):
            raise ValueError("Invalid card or label")
        groups[ANIMALS[y]][source].append((y, answer, judge, near))
    if any(len(group[src]) != n for group in groups.values() for src, n in per_animal.items()):
        raise ValueError("Card mix differs from the agreed counts per animal")
    sources = {src: [r for group in groups.values() for r in group[src]] for src in per_animal}
    animals = {name: {src: _row(rows) for src, rows in group.items()} for name, group in groups.items()}
    summary = {src: _row(rows) for src, rows in sources.items()}
    return dict(primary=conditional(animals, first, second, per_animal), by_source=summary,
                by_animal=animals, overall=_row([r for rows in sources.values() for r in rows]))


def summarize(cards, answers):
    """Retain the original 151 comparison and descriptive map result."""
    result = aggregate(cards, answers, PER_ANIMAL, "original", "human")
    summary = result["by_source"]
    diff = 4*summary["map"]["owner"]["correct"]-3*summary["original"]["owner"]["correct"]
    result["map_minus_original_pp"] = 100*diff/120
    return result
