"""Replay the original transfer world's rare exception with noisy readings."""
import numpy as np

from bias_world import _predict
from reuse_world import target


TRAIN, TEST = 4096, 2048


def _sequences(rng):
    """Draw unique action histories and extract their eight latest actions."""
    lengths = np.r_[rng.integers(12, 31, TRAIN), rng.integers(40, 65, TEST)]
    words = rng.integers(0, 3, (len(lengths), 64), dtype=np.int8)
    words[np.arange(64) >= lengths[:, None]] = -1
    seen = set()
    for row, length in zip(words, lengths):
        while row.tobytes() in seen:
            row[:length] = rng.integers(0, 3, length, dtype=np.int8)
        seen.add(row.tobytes())
    suffixes = np.take_along_axis(words, lengths[:, None] - np.arange(1, 9), axis=1)
    return words, suffixes


def generate(record, family):
    """Pair words and sensor errors across pair and near for the same memory.

    The evaluator's trigger identifies exactly where the original targets
    differ, even if the supplied rule makes errors of its own. The learner
    can observe suffixes, prior and readings. Truth and trigger stay hidden.
    """
    if family not in ('pair', 'near'):
        raise ValueError(f'Unknown rare exception family {family!r}')
    seed, index = record['seed'], record['index']
    words, suffixes = _sequences(np.random.default_rng([88702, seed, index, 0]))
    prior = _predict(record['rule'], words)
    pair = _predict(target('pair', seed, index), words)
    near = _predict(target('near', seed, index), words)
    truth = pair if family == 'pair' else near
    sensors = np.random.default_rng([88702, seed, index, 1])
    errors = (sensors.random((len(words), 3)) < .2).astype(np.int8)
    return dict(words=words, suffixes=suffixes, prior=prior, truth=truth,
                readings=truth[:, None] ^ errors, trigger=pair ^ near)
