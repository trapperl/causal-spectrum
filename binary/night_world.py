"""Simulate binary evidence, future feedback, and an independent long-word test.

Only words, the retrieved prediction, candidate outputs and the allowed prefix
of readings are available for prediction. Family, noise, true answers and all
row identities are reserved for the simulator and evaluator.
"""
from functools import lru_cache
from itertools import product
import json

import numpy as np

from reuse_scale import BANK, responses


EVIDENCE, FEEDBACK, AUDIT = 96, 32, 64
WIDTH = EVIDENCE + FEEDBACK + AUDIT
SPLITS = ('train', 'dev', 'test')


def _words(rng):
    """Draw a shared set of distinct words, keeping the final block longer."""
    words = {}
    for stop, lo, hi in ((EVIDENCE + FEEDBACK, 8, 28), (WIDTH, 36, 64)):
        while len(words) < stop:
            w = tuple(rng.integers(3, size=int(rng.integers(lo, hi+1))).tolist())
            words[w] = None
    return list(words)


@lru_cache(maxsize=2)
def _bank(size):
    """Split target behaviors once. Search always keeps the entire table.

    Equivalent rules and their complements must fall in the same group on
    the auxiliary panel. Distinct rules can collide on a finite panel, so
    this may also keep some nonequivalent rules together.
    """
    entries = json.loads(BANK.read_text())['entries']
    recurrent = [i for i, e in enumerate(entries) if len(e['worlds']) >= 2]
    if size == 'tiny':
        entries = [entries[i] for i in recurrent[:8]]
        recurrent = list(range(8))
    elif size != 'full':
        raise ValueError('Unknown memory bank')
    rules = [e['rule'] for e in entries]
    rng = np.random.default_rng(88800)
    panel = [w for k in range(5) for w in product(range(3), repeat=k)]
    panel.extend(tuple(rng.integers(3, size=32).tolist()) for _ in range(128))
    y = responses(rules, panel)
    packed = np.packbits(y ^ y[:, :1], axis=1)
    keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first, group = np.unique(keys, return_index=True, return_inverse=True)
    # The first rows are constants, individual memories and complements.
    novel = np.flatnonzero(first >= 2 + 2*len(rules))
    assignment = np.full(len(first), -1, dtype=np.int8)
    # Keep roughly 60%, 20% and 20% of the distinct groups for each stage.
    assignment[rng.permutation(novel)] = np.resize([0, 0, 0, 1, 2], len(novel))
    pools = {s: np.flatnonzero(assignment[group] == j) for j, s in enumerate(SPLITS)}
    return rules, 2 + np.asarray(recurrent), pools


def _targets(rng, pool, table, prior):
    """Reject pairs indistinguishable from a constant or the retrieved bit."""
    ids = np.empty(len(prior), dtype=np.intp)
    pending = np.arange(len(prior))
    for _ in range(64):
        if not len(pending):
            return ids
        ids[pending] = rng.choice(pool, len(pending))
        y = table[ids[pending], :EVIDENCE]
        misses = (y != prior[pending, :EVIDENCE]).sum(1)
        pending = pending[(misses == 0) | (misses == EVIDENCE) | (y.min(1) == y.max(1))]
    raise RuntimeError('Could not draw a distinguishable pair')


def make(seed, n, size='full', stress=False, split='train'):
    """Return a matched episode batch, split into 96, 32 and 64 columns.

    Families 0–4 follow, invert, replace, patch or abandon a stored rule.
    In stress worlds family 4 keeps its true rule but all reports are
    systematically inverted, matching a family 1 episode exactly.
    """
    if split not in SPLITS or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError('Invalid split or episode count')
    rules, recurring, pools = _bank(size)

    def source(part):
        return np.random.default_rng([88801, seed, SPLITS.index(split), int(stress), part])

    words = _words(source(0))
    table = responses(rules, words)
    # Coprime periods balance all 15 cells even when n is not divisible by 15.
    # Every family 4 row follows a family 1 row at the same noise level.
    order = source(1).permutation(n)
    family = np.empty(n, np.int8)
    noise = np.empty(n, np.int8)
    family[order] = np.resize(np.array([1, 0, 2, 4, 3], np.int8), n)
    levels = (5, 15, 30) if stress else (0, 10, 20)
    noise[order] = np.resize(np.array(levels, np.int8), n)
    prior_id = source(2).choice(recurring, n)
    twin = np.full(n, -1, dtype=np.intp)
    if stress:
        fault = order[3::5]
        true_flip = order[::5][:len(fault)]
        prior_id[fault] = prior_id[true_flip]
        twin[fault], twin[true_flip] = true_flip, fault

    prior = table[prior_id]
    clean = prior.copy()
    clean[family == 1] ^= 1
    replace = family == 2
    target_id = np.full(n, -1, dtype=np.intp)
    target_id[replace] = _targets(source(3), pools[split], table, prior[replace])
    clean[replace] = table[target_id[replace]]
    patch = family == 3
    suffix = np.array([3*w[-2] + w[-1] if stress else w[-1] for w in words])
    exceptions = source(4).integers(9 if stress else 3, size=(int(patch.sum()), 1))
    clean[patch] ^= suffix == exceptions
    if not stress:
        count = int((family == 4).sum())
        clean[family == 4] = source(5).integers(2, size=(count, WIDTH), dtype=np.int8)
    errors = source(6).integers(100, size=clean.shape, dtype=np.int8) < noise[:, None]
    observed = clean ^ errors
    if stress:
        observed[fault] = observed[true_flip]

    return dict(words=words, table=table, prior=prior, observed=observed, clean=clean,
                family=family, noise=noise, prior_id=prior_id, target_id=target_id, twin=twin,
                spec=dict(size=size, split=split, stress=bool(stress), rules=len(rules),
                          recurring=len(recurring), pair_targets=len(pools[split])))
