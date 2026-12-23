"""Matched synthetic worlds for testing when a stored rule stops predicting.

Each row uses a distinct action sequence. Only x, prior and readings are
observable by the correction policy. Truth and regime are evaluator fields.
"""
import numpy as np


TRAIN, TEST = 512, 256
FAMILIES = ('stable', 'flip', 'local', 'replace', 'mixed', 'unseen', 'drift')


def _words(rng):
    """Draw distinct sequences, padding each one on the right with -1."""
    sizes = np.r_[rng.integers(12, 31, TRAIN), rng.integers(40, 65, TEST)]
    words = rng.integers(0, 3, (TRAIN + TEST, 64), dtype=np.int8)
    words[np.arange(64) >= sizes[:, None]] = -1
    seen = set()
    for row, length in zip(words, sizes):
        while row.tobytes() in seen:
            row[:length] = rng.integers(0, 3, length, dtype=np.int8)
        seen.add(row.tobytes())
    return words


def _predict(memory, words):
    edges = np.asarray(memory['next'])
    state = np.zeros(len(words), dtype=np.intp)
    for actions in words.T:
        valid = actions >= 0
        state[valid] = edges[state[valid], actions[valid]]
    return np.asarray(memory['out'], dtype=np.int8)[state]


def streams(memory, seed, index):
    """Generate paired worlds with the same words and observation errors."""
    def random_source(part):
        return np.random.default_rng([88701, seed, index, part])

    words = _words(random_source(0))
    prior = _predict(memory, words)
    n = len(prior)
    x = random_source(1).integers(0, 2, (n, 8), dtype=np.int8)
    secret = random_source(2)
    a, b = secret.permutation(8)[:2]
    patterns = secret.permutation(4)
    code = 2 * x[:, a] + x[:, b]
    local = (code == patterns[0]).astype(np.int8)
    mixed = local.copy()
    mixed[code == patterns[1]] = 2

    # Remove the trigger from calibration by drawing those two bits uniformly
    # from the other three patterns. Other bits and held-out rows stay paired.
    unseen_x = x.copy()
    removed = np.flatnonzero(local[:TRAIN])
    redraw = random_source(3).choice(patterns[1:], size=len(removed))
    unseen_x[removed, a] = redraw // 2
    unseen_x[removed, b] = redraw % 2
    unseen = local.copy()
    unseen[:TRAIN] = 0
    drift = local.copy()
    drift[TRAIN:] = 0

    # Unique words make one independent fair draw per row a fixed random
    # response per sequence in this world, shared across corresponding cases.
    alternative = random_source(4).integers(0, 2, n, dtype=np.int8)
    noise = (random_source(5).random((n, 3)) < 0.2).astype(np.int8)

    def make(regime, context=x):
        truth = np.where(regime == 2, alternative, prior ^ regime)
        return dict(words=words.copy(), x=context.copy(), prior=prior.copy(),
                    truth=truth, readings=truth[:, None] ^ noise, regime=regime)

    return dict(stable=make(np.zeros_like(local)), flip=make(np.ones_like(local)),
                local=make(local), replace=make(2 * local), mixed=make(mixed),
                unseen=make(unseen, unseen_x), drift=make(drift))


def stream(memory, seed, index, family):
    """Return a single world. Use streams for comparisons across families."""
    if family not in FAMILIES:
        raise ValueError(f'Unknown world family {family!r}')
    return streams(memory, seed, index)[family]
