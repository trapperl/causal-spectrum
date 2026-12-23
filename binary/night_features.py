"""Construct a replay of the alternatives available at each evidence prefix."""
from hashlib import sha256
from itertools import product

import numpy as np

from night_search import BLOCK, FIT, STAGES, search
from night_world import EVIDENCE, FEEDBACK

KEEP, REVERSE, PATCH, LIBRARY = range(4)
ENDINGS = [p for k in (1, 2, 3) for p in product(range(3), repeat=k)]


def contrasts(words):
    """Allowed local corrections, in order of increasing suffix length."""
    return np.asarray([[w[-len(p):] == p for w in words] for p in ENDINGS], dtype=np.int8)


def contexts(words, table, prior, readings, torch=None, verify=False):
    """Predictors may only see the first 96 observations. No clean labels.

    Code 0..16 bins disagreement with the old rule. After opening a search,
    append bins for library and suffix check errors, library fit and ties.
    Each refinement is a finite partition of observable evidence.
    """
    if readings.shape != (len(prior), EVIDENCE):
        raise ValueError('Expected exactly the evidence columns')
    local = contrasts(words[:EVIDENCE])
    delta = prior[:, :EVIDENCE] ^ readings
    patch, _, _ = search(local, delta)  # A small CPU search over 39 endings.
    library, misses, ties = search(table[:, :EVIDENCE], readings, torch, verify=verify)
    n = len(readings)
    check = np.arange(EVIDENCE) % BLOCK >= FIT
    total = np.arange(1, STAGES + 1) * BLOCK
    old = delta.reshape(n, STAGES, BLOCK).sum(2).cumsum(1)
    passive = ((16 * old + total//2) // total).astype(np.int32)
    active = np.empty_like(passive)
    for t, end in enumerate(total):
        # Fit and check sets remain disjoint for the entire trajectory.
        cols = np.flatnonzero(check[:end])
        p = local[patch[:, t, None], cols]
        b = table[library[:, t, None], cols]
        patch_bad = (delta[:, cols] != p).sum(1)
        bank_bad = (readings[:, cols] != b).sum(1)
        def bucket(errors):
            return (4*errors + len(cols)//2) // len(cols)
        fit_bin = np.minimum(3, (8*misses[:, t]) // ((t+1)*FIT))
        code = (passive[:, t]*5 + bucket(patch_bad))*5 + bucket(bank_bad)
        active[:, t] = (code*4 + fit_bin)*2 + (ties[:, t] == 1)
    digest = sha256()
    for values in (library, patch, misses, ties, passive, active):
        digest.update(values.astype('<i4', copy=False).tobytes())
    return dict(passive=passive, active=active, patch=patch, library=library,
                signature=digest.hexdigest())


def losses(x, words, table, prior, answers):
    """Return integer errors per candidate and stage for a disjoint panel."""
    n, width = answers.shape
    local = contrasts(words)
    err = np.empty((n, STAGES, 4), dtype=np.int16)
    before = (prior ^ answers).sum(1)
    err[:, :, KEEP] = before[:, None]
    err[:, :, REVERSE] = width - before[:, None]
    for t in range(STAGES):
        flip = local[x['patch'][:, t]]
        err[:, t, PATCH] = (prior ^ flip ^ answers).sum(1)
        err[:, t, LIBRARY] = (table[x['library'][:, t]] ^ answers).sum(1)
    return err


def replay(world, split, torch=None, verify=False):
    """Expose only noisy feedback for learning, only clean audit for scoring."""
    if split not in ('train', 'dev', 'test'):
        raise ValueError('Unknown split')
    words, table, prior = world['words'], world['table'], world['prior']
    x = contexts(words, table, prior, world['observed'][:, :EVIDENCE], torch, verify)
    end = EVIDENCE + FEEDBACK
    if split == 'test':
        panel, target = slice(end, None), world['clean']
    else:
        panel, target = slice(EVIDENCE, end), world['observed']
    return dict(passive=x['passive'], active=x['active'], signature=x['signature'],
                errors=losses(x, words[panel], table[:, panel], prior[:, panel], target[:, panel]))
