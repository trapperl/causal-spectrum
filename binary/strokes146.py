"""Transfer a stroke prior between animal sketches, one target species at a time.

One style per animal. The prediction at a dot sees earlier dots in reading
order. The target never supplies donor counts for itself. Only the evaluation
of the frozen predictions uses floating point.
"""

from math import comb, sqrt
from pathlib import Path

import numpy as np


ANIMALS = "bird cat dog frog horse elephant fish giraffe rabbit butterfly".split()
NEAR = ((0, -1), (-1, 0), (-1, -1), (-1, 1), (0, -2),
        (-2, 0), (-1, 2), (-1, -2), (0, -3), (-2, 1))
LEVELS = (0, 2, 4, 7, 10)
TRUST = (1, 4, 4, 6, 8)
SCALE = 1_000_000
CODES = 1 << LEVELS[-1]
SHUFFLE = 146031
MODES = ("local", "target", "aligned", "shuffled")


def contexts(x):
    """Return the same zero-padded causal codes as picture_memory.contexts."""
    x = np.asarray(x)
    if x.ndim != 3 or x.dtype.kind not in "biu" or np.any((x < 0) | (x > 1)):
        raise ValueError("Expected binary images (n, h, w)")
    _, h, w = x.shape
    pad = np.pad(x.astype(np.uint16), ((0, 0), (3, 0), (3, 3)))
    code = np.zeros_like(x, dtype=np.uint16)
    for b, (dy, dx) in enumerate(NEAR):
        code |= pad[:, 3+dy:3+dy+h, 3+dx:3+dx+w] << b
    return code


def _permutation():
    """Scramble donor codes, preserving left, above and the amount of ink."""
    rng = np.random.default_rng(SHUFFLE)
    groups = {}
    for c in range(CODES):
        groups.setdefault((c & 3, c.bit_count()), []).append(c)
    perm = np.empty(CODES, dtype=np.int64)
    for group in groups.values():
        order = rng.permutation(group)
        perm[order] = np.roll(order, 1)
    return perm


def _counts(indices, ink, size):
    n = np.bincount(indices.ravel(), minlength=size)
    k = np.bincount(indices[ink.astype(bool)], minlength=size)
    return np.stack((n, k)).astype(np.int64, copy=False)


def _update(n, k, weight, parent):
    return (SCALE*k + weight*parent + (n+weight)//2)//(n+weight)


def _prior(pool):
    # Add one inked and one blank pseudo-observation at each pooled code.
    return _update(*pool, 2, SCALE//2)


def _fit(x, code, donor):
    places = np.arange(x.shape[1], dtype=np.int64)
    tables = [_counts((places << b)+(code & ((1 << b)-1)), x, x.shape[1] << b)
              for b in LEVELS]
    pooled = _prior(_counts(code, x, CODES))
    aligned = _prior(donor)
    return tables, (None, pooled, aligned, aligned[_permutation()])


def _local(tables, place, query):
    p = SCALE//5
    for b, weight, table in zip(LEVELS[:-1], TRUST[:-1], tables[:-1], strict=True):
        n, k = table[:, (place << b)+(query & ((1 << b)-1))]
        p = _update(n, k, weight, p)
    n, k = tables[-1][:, (place << LEVELS[-1])+query]
    return p, n, k


def _finish(n, k, parent):
    return np.clip(_update(n, k, TRUST[-1], parent), SCALE//500, SCALE-SCALE//500)


def _predict(x, code, query, donor):
    """All four forecasts precede scoring. Prior tables contain 1,024 integers."""
    tables, priors = _fit(x, code, donor)
    p, n, k = _local(tables, np.arange(x.shape[1], dtype=np.int64), query)
    for label, prior in zip(MODES, priors, strict=True):
        parent = p if prior is None else (p + prior[query] + 1)//2
        yield label, _finish(n, k, parent)


def draw(x, donor, uniforms):
    """Sample every mode with the same random thresholds and its own past dots."""
    if x.shape[1:] != (28, 28) or not len(x):
        raise ValueError("Expected nonempty 28 by 28 training sketches")
    if (uniforms.shape[1:] != (28, 28) or uniforms.dtype != np.int64
            or np.any((uniforms < 0) | (uniforms >= SCALE))):
        raise ValueError("Expected int64 thresholds from zero through SCALE-1")
    if (donor.shape != (2, CODES) or donor.dtype.kind not in "iu"
            or np.any(donor < 0) or np.any(donor[1] > donor[0])):
        raise ValueError("Expected pooled donor occurrence and ink counts")
    code = contexts(x).reshape(len(x), -1)
    tables, priors = _fit(x.reshape(code.shape), code, donor.astype(np.int64))
    pad = np.zeros((len(MODES), len(uniforms), 31, 34), dtype=np.int64)
    for r, c in np.ndindex(28, 28):
        query = sum(pad[:, :, 3+r+dy, 3+c+dx] << b for b, (dy, dx) in enumerate(NEAR))
        p, n, k = _local(tables, r*28+c, query)
        for i, prior in enumerate(priors[1:], start=1):
            p[i] = (p[i] + prior[query[i]] + 1)//2
        pad[:, :, r+3, c+3] = uniforms[:, r, c] < _finish(n, k, p)
    return pad[:, :, 3:, 3:-3].astype(np.uint8)


def _score(x, test, donor, sizes):
    code = contexts(x).reshape(len(x), -1)
    query = contexts(test).reshape(len(test), -1)
    ink = test.reshape(len(test), -1)
    scores = {}
    for size in sizes:
        rows = x[:size].reshape(size, -1)
        out = scores[size] = {}
        for label, p in _predict(rows, code[:size], query, donor):
            correct = np.where(ink, p, SCALE-p)
            out[label] = -np.log2(correct/SCALE).mean(axis=1)
    return scores


def sign_p(wins, losses):
    """Two-sided exact paired sign test for reporting. Omit tied pairs."""
    n = int(wins + losses)
    tail = sum(comb(n, j) for j in range(int(min(wins, losses))+1))
    return min(1.0, (2*tail)/(1 << n))


def decision(gains, margin):
    ahead = all(g[margin] > 0 for g in gains.values())
    return dict(ahead=ahead, supported=ahead and all(g["sign_p"] <= .05 for g in gains.values()))


def _summary(rows):
    """Per-sketch SE within species, descriptive between-species SE for means."""
    gains = {}
    for name in ("local", "target", "shuffled"):
        delta = rows[name] - rows["aligned"]
        gains[name] = dict(bits_saved=float(delta.mean()), better=int((delta > 0).sum()),
                           worse=int((delta < 0).sum()),
                           paired_se=float(delta.std(ddof=1)/sqrt(len(delta))) if len(delta) > 1 else None)
    return dict(bits_per_pixel={k: float(v.mean()) for k, v in rows.items()}, gains=gains)


def compare(train, test, sizes=(8, 32, 128), donors=1024, names=None):
    """Sequences of disjoint binary stacks, one pair per species in matching order."""
    sizes = tuple(map(int, sizes))
    names = [str(i) for i in range(len(train))] if names is None else list(map(str, names))
    if (len(train) < 2 or len(test) != len(train) or len(names) != len(train)
            or len(set(names)) != len(names) or not sizes or min(sizes) < 1 or donors < 1):
        raise ValueError("Need distinct classes, positive budgets and matching data")
    pools = []
    for x, y in zip(train, test, strict=True):
        if (x.shape[1:] != (28, 28) or y.shape[1:] != (28, 28)
                or len(x) < max(donors, *sizes) or len(y) != len(test[0]) or not len(y)):
            raise ValueError("Need enough 28 by 28 sketches and balanced nonempty tests")
        pools.append(_counts(contexts(x[:donors]), x[:donors], CODES))
    total = np.sum(pools, axis=0)
    scores = [_score(x[:max(sizes)], y, total-pool, sizes)
              for x, y, pool in zip(train, test, pools, strict=True)]
    by_size = {}
    for size in sizes:
        means = {k: np.array([s[size][k].mean() for s in scores]) for k in scores[0][size]}
        summary = _summary(means)
        for gain in summary["gains"].values():
            gain["sign_p"] = sign_p(gain["better"], gain["worse"])
        by_size[str(size)] = dict(**summary, each={
            name: _summary(s[size]) for name, s in zip(names, scores, strict=True)})
    # Standalone dense int64 count payload if retained, excluding working arrays.
    return dict(by_size=by_size, primary=32 if 32 in sizes else None, donors_per_other=int(donors),
                test_per_animal=len(test[0]), scale=SCALE, permutation_seed=SHUFFLE,
                local_table_bytes=2*8*28*28*sum(1 << b for b in LEVELS),
                extra_prior_bytes=dict(local=0, target=8*CODES, aligned=8*CODES, shuffled=8*CODES))


def load_split(folder, smoke=False):
    """Preserve the original training split and reserve fresh tests beyond it."""
    donors, count, start = (32, 16, 1000) if smoke else (1024, 256, 71400)
    sizes = (8, 32) if smoke else (8, 32, 128)
    train, test = [], []
    for i, name in enumerate(ANIMALS):
        x = np.load(Path(folder)/f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if (len(x) < max(start+count, 1400+donors) or x.dtype != np.uint8
                or x.shape[1:] not in ((784,), (28, 28))):
            raise ValueError(f"Need complete Quick, Draw! data for {name}")
        r = np.random.default_rng(i).permutation(len(x))
        train.append(x[r[1400:1400+donors]].reshape(-1, 28, 28) >= 100)
        test.append(x[r[start:start+count]].reshape(-1, 28, 28) >= 100)
    return train, test, sizes, donors


def run(folder, smoke=False):
    train, test, sizes, donors = load_split(folder, smoke)
    return dict(smoke=smoke, train_start=1400, test_start=1000 if smoke else 71400,
                **compare(train, test, sizes, donors, ANIMALS))
