"""Private generator for 168 §8B. Only cue, action and output format are inputs.

The caller sends a training answer *after* committing its prediction. The level,
novelty flag and u are for auditing and scoring only. No IDs cross that boundary.
"""
from collections import Counter
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Trial:
    cue: bytes
    action: int
    channel: int
    answer: int
    level: int
    novel: bool
    u: int


# Widths are 2 text bytes, 4 row-major pixels and 4 signed PCM bytes.
_CODES = ((97, 98), (32, 224), (192, 64))
_SOURCE = (0, 0, 1, 1, 1, 1, 2, 2, 2, 2)
_LEVEL = (1, 1, 1, 1, 2, 2, 3)


def _stream(seed, world, blind):
    if type(world) is not int or not 0 <= world < 16:
        raise ValueError("world must be in 0..15")
    if type(seed) is not int or seed < 0:
        raise ValueError("invalid seed")
    return Random(32 * seed + 2 * world + int(blind))


def _spellings(rng):
    """The four pairs are shuffled before assigning bit positions in x."""
    text = rng.sample(range(2), 2)
    pixels = rng.sample(range(2, 6), 3)
    pcm = rng.sample(range(6, 10), 3)
    pairs = [(text[0], pixels[0]), (text[1], pcm[0]),
             (pixels[1], pcm[1]), (pixels[2], pcm[2])]
    rng.shuffle(pairs)
    slots = [i for pair in pairs for i in pair]
    # Includes fixed values at the two unused addresses.
    origin = [rng.randrange(2) for _ in _SOURCE]
    groups = [[] for _ in range(16)]
    for x in range(256):
        bits = origin.copy()
        for j, i in enumerate(slots):
            bits[i] ^= (x >> j) & 1
        cue = bytes(_CODES[ch][b] for ch, b in zip(_SOURCE, bits))
        u = sum((((x >> j) ^ (x >> (j+1))) & 1) << (j//2)
                for j in range(0, 8, 2))
        groups[u].append(cue)
    if any(len(g) != 16 for g in groups) or len({c for g in groups for c in g}) != 256:
        raise ValueError("invalid cue partition")
    for g in groups:
        rng.shuffle(g)
    return groups


def _selected(u, d):
    return ((u ^ (u >> 2)) & 1) == d


def _response(u, probe):
    if probe < 4:
        return (u >> probe) & 1
    v0 = (u ^ (u >> 1)) & 1
    v1 = ((u >> 2) ^ (u >> 3)) & 1
    return (v0, v1, v0 & v1)[probe - 4]


def _block(level, confirmation, d):
    """Return (u, spelling rank) pairs before shuffling a 256-trial block."""
    if level == 1:
        return [(u, i) for u in range(16) for i in range(16)]
    start = 2 if confirmation else 0
    rows = [(u, i) for u in range(16) if level == 2 or _selected(u, d)
            for i in (start, start + 1)]
    return rows * (8 if level == 2 else 16)


def _prepare(world, train_seed):
    rng = _stream(train_seed, world, False)
    groups = _spellings(rng)
    actions = rng.sample(range(256), 7)
    channels = rng.sample(range(3), 3) + rng.sample(range(3), 3) + [world % 3]
    polarity = [rng.randrange(2) for _ in actions]
    d = world % 2

    def trial(probe, u, i):
        ch = channels[probe]
        value = _response(u, probe) ^ polarity[probe]
        return Trial(groups[u][i], actions[probe], ch, _CODES[ch][value],
                     _LEVEL[probe], probe == 6 and not _selected(u, d), u)

    train = []
    for stage in ([0, 1, 2, 3], [4, 5], [6]):
        rng.shuffle(stage)
        for probe in stage:
            for confirmation in (False, True):
                keys = _block(_LEVEL[probe], confirmation, d)
                rng.shuffle(keys)
                train.extend(trial(probe, u, i) for u, i in keys)
    if len(train) != 3584 or any(t.novel for t in train):
        raise ValueError("invalid teaching schedule")
    return train, trial


def teaching(world: int, train_seed: int) -> list[Trial]:
    """Training-only input for timing. Never construct blind trials here."""
    return _prepare(world, train_seed)[0]


def build(world: int, train_seed: int, test_seed: int) -> tuple[list[Trial], list[Trial]]:
    train, trial = _prepare(world, train_seed)
    # One fixed per-u permutation defines disjoint fitting, confirmation and
    # audit subsets. The separate test stream only randomizes presentation.
    test = [trial(probe, u, i) for probe in (4, 5, 6)
            for u in range(16) for i in range(4, 16)]
    _stream(test_seed, world, True).shuffle(test)
    trained = {r.cue for r in train if r.level >= 2}
    audit = {r.cue for r in test}
    known = {r.u for r in train if r.level == 3}
    primary = [r for r in test if r.novel]
    if (len(trained) != 64 or len(audit) != 192 or trained & audit
            or len({(r.action, r.cue) for r in test}) != 576
            or len(known) != 8 or any(r.u in known for r in primary)
            or sorted(Counter(r.answer for r in primary).values()) != [24, 72]):
        raise ValueError("invalid withheld partition")
    return train, test
