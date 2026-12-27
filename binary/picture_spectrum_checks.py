"""Read published rabbit and local font data by joint compatibility, with abstention."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

import numpy as np

from effect_rows import EffectTable
from picture_spectrum import Pictures, _pick, _split, discover
from picture_spectrum_run import digest, glyphs, rabbits

PLATE = Path(__file__).resolve().parents[1] / 'results/pictures/rabbit-closest.png'
SHA = '1670aa24385f6db27e78297aba0195e7739a7c8d6f8534ab31edcb6ddb90f0b3'


def joint_prefix(x, width=6):
    """Prefer the largest TV from independence with the entire partial block."""
    masks = [int.from_bytes(col.tobytes(), 'little') for col in np.packbits(x.T, axis=1)]
    n = len(x)
    free = {p for p, m in enumerate(masks) if 0 < m.bit_count() < n}
    ones = [m.bit_count() for m in masks]
    universe = (1 << n) - 1
    groups, path, changed = [], [], 0
    while free:
        block, cells = [], [universe]
        while free and len(block) < width:
            def priority(j):
                count = ones[j]
                departure = sum(abs(n*(s & masks[j]).bit_count() - s.bit_count()*count)
                                for s in cells)
                return departure, count*(n-count), -j
            chosen = max(free, key=priority)
            if len(block) > 1:
                last = path[-1]
                single = max(free, key=lambda p: (abs(n*(masks[last] & masks[p]).bit_count()
                                                      - ones[p]*ones[last]),
                                                  ones[p]*(n-ones[p]), -p))
                changed += int(chosen != single)
            free.remove(chosen)
            block.append(chosen)
            path.append(chosen)
            cells = [u for s in cells for u in (s & masks[chosen], s & ~masks[chosen]) if u]
        groups.extend(_split(tuple(block), x))
    return groups, changed


def encode(x, groups):
    return list(zip(*(np.packbits(x[:, g], axis=1, bitorder='little')[:, 0].tolist()
                      for g in groups)))


def partition(rows, tags):
    t = EffectTable(('name', 'surround'))
    counts = Counter()
    for row, tag in zip(rows, tags, strict=True):
        for b, code in enumerate(row):
            counts[b, code] += 1
            t.add((b, code), 'name', tag)
            t.add((b, code), 'surround', (b, tag, row[b-1] if b else -1,
                                          row[b+1] if b+1 < len(row) else -1))
    return t.freeze(), counts


def classes(t, counts, floor, seed=None):
    # Move observed spellings among class slots. Preserve even per-class
    # support, since only equal-frequency spellings within one block swap.
    groups = defaultdict(list)
    for key in sorted(counts):
        identity = (key[0], t.label(key)) if counts[key] >= floor else ('single', key)
        groups[identity].append(key)
    slots = {k: group[0] for group in groups.values() for k in group}
    if seed is not None:
        rng = Random(seed)
        strata = defaultdict(list)
        for k in sorted(slots):
            strata[k[0], counts[k]].append(k)
        permuted = {}
        for keys in strata.values():
            other = list(keys)
            rng.shuffle(other)
            for k, old in zip(keys, other):
                permuted[k] = slots[old]
        assert Counter(slots.values()) == Counter(permuted.values())
        assert Counter((v, counts[k]) for k, v in slots.items()) == Counter(
            (v, counts[k]) for k, v in permuted.items())
        slots = permuted
    buckets = defaultdict(list)
    for k, role in slots.items():
        buckets[role].append(k)
    pairs = {(a, b) for members in buckets.values() for a, b in combinations(sorted(members), 2)}
    return slots, pairs


def read(rows, tags, held, slots):
    """Read a whole tuple and, separately, a greedily selected joint prefix.

    No evidence is multiplied or added across blocks. A surviving training
    image must satisfy every question already asked in this prefix.
    """
    def project(row):
        return tuple(slots.get((b, v), (b, v)) for b, v in enumerate(row))
    ref = list(map(project, rows))
    active = tuple(i for i, t in enumerate(tags) if t[0] == 'glyph')
    memo = {}
    calls = []
    for truth, row in held:
        key = project(row)
        page = {tags[i] for i in active if ref[i] == key}
        whole = next(iter(page)) if len(page) == 1 else None
        eligible, path, substitutes = active, [], 0
        while eligible:
            names = {tags[i] for i in eligible}
            if len(names) == 1:
                break
            if eligible not in memo:
                def split(b):
                    sizes = Counter(ref[i][b] for i in eligible)
                    return len(eligible)**2 - sum(n*n for n in sizes.values())
                best = max(range(len(row)), key=split)
                memo[eligible] = best if split(best) else None
            b = memo[eligible]
            if b is None:
                break
            eligible = tuple(i for i in eligible if ref[i][b] == key[b])
            substitutes += sum(rows[i][b] != row[b] for i in eligible)
            path.append((b, eligible))
        picked = tags[eligible[0]] if eligible and len(names) == 1 else None
        calls.append((truth, whole, picked, path, substitutes))
    return calls


def summarize(calls, baseline):
    return dict(correct=sum(t == a for t, _, a, _, _ in calls),
                abstained=sum(a is None for _, _, a, _, _ in calls),
                full_correct=sum(t == a for t, a, _, _, _ in calls),
                full_abstained=sum(a is None for _, a, _, _, _ in calls),
                calls_with_substitutions=sum(bool(n) for *_, n in calls),
                substituted_rows=sum(n for *_, n in calls),
                changed_paths=sum(a[3] != b[3] for a, b in zip(calls, baseline)),
                changed_answers=sum(a[2] != b[2] for a, b in zip(calls, baseline)))


def replay(model, tags, slots, check=False):
    """Track when a gallery draw actually expands to a different spelling."""
    roles = [tuple(slots.get((b, code), (b, code)) for b, code in enumerate(row))
             for row in model.codes]
    sources = defaultdict(list)
    for j, row in enumerate(roles):
        for role in row:
            sources[role].append(j)
    draws = []
    for tag in sorted(set(tags)):
        for seed in (0, 1):
            rng, previous, codes, swaps = Random(seed), -1, [], 0
            for b in range(len(model.groups)):
                choices = [i for i in model.examples[tag] if b == 0 or roles[i][b-1] == previous]
                original = _pick(choices, rng)
                previous = roles[original][b]
                source = _pick(sources[previous], rng)
                emitted = model.codes[source][b]
                codes.append(emitted)
                swaps += int(emitted != model.codes[original][b])
            if check:
                image, _ = model.draw(tag, seed)
                assert tuple(codes) == model.encode([image])[0]
            draws.append((tuple(codes), swaps))
    return draws


def draw_audit(model, tags):
    raw = replay(model, tags, {})
    counts = Counter((b, code) for row in model.codes for b, code in enumerate(row))
    result = {}
    for floor in (1, 2):
        slots, _ = classes(model.table, counts, floor)
        samples = replay(model, tags, slots, floor == 1)
        result[f'floor_{floor}'] = dict(drafts=len(samples),
            expansions=sum(n for _, n in samples),
            drafts_with_expansion=sum(n > 0 for _, n in samples),
            changed_vs_raw=sum(a != b for (a, _), (b, _) in zip(samples, raw)))
    return result


def compare(train, dev, tags, targets, groups):
    rows, queries = encode(train, groups), encode(dev, groups)
    table, counts = partition(rows, tags)
    held = list(zip(targets, queries))
    base = read(rows, tags, held, {})
    result = dict(blocks=len(groups), histories=table.audit(), tests=len(held),
                  raw=summarize(base, base))
    for floor in (1, 2):
        slots, pairs = classes(table, counts, floor)
        if any(table.probe(a, b) is not None for a, b in pairs):
            raise AssertionError('unequal laws')
        real = read(rows, tags, held, slots)
        merged = {k for pair in pairs for k in pair}
        info = dict(removed=len(counts)-len(set(slots.values())), exchange_pairs=len(pairs),
                    supports=dict(Counter(counts[k] for k in merged)),
                    result=summarize(real, base))
        controls = defaultdict(Counter)
        for seed in range(32):
            null, other = classes(table, counts, floor, seed)
            score = summarize(read(rows, tags, held, null), base)
            score['false_pairs'] = len(other - pairs)
            for key, value in score.items():
                controls[key][value] += 1
        info['shuffled_histograms'] = dict(controls)
        result[f'floor_{floor}'] = info
    return result


def run():
    if sha256(PLATE.read_bytes()).hexdigest() != SHA:
        raise ValueError('different published plate')
    records = [*rabbits(PLATE), *glyphs()]
    train = [(tag, x) for dev, tag, x in records if not dev]
    held = [(tag, x) for dev, tag, x in records if dev and tag[0] == 'glyph']
    tags, images = zip(*train)
    targets, pictures = zip(*held)
    x = np.stack(images).reshape(len(images), -1)
    y = np.stack(pictures).reshape(len(pictures), -1)
    groups, _ = discover(x, 6)
    expanded, changes = joint_prefix(x)
    reference = Pictures(np.stack(images), tags)
    if reference.groups != groups or reference.codes != encode(x, groups):
        raise AssertionError('reference order drift')
    first = compare(x, y, tags, targets, groups)
    if first['histories'] != reference.table.audit():
        raise AssertionError('reference counts drift')
    return dict(training=digest(train), letters=digest(held), original=first,
                linked_draws=draw_audit(reference, tags),
                earlier_joint=compare(x, y, tags, targets, expanded),
                choices_different_from_last_only=changes)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=2))
