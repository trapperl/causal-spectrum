"""Matched second opinions for the adaptive binary evidence experiment.

Only the requested prefix of a response panel enters a decision. The source
condition and level are evaluator metadata. The separate feedback panel can
score training and development decisions after they are made.
"""
import numpy as np

from night_world import EVIDENCE, FEEDBACK

CHECKS = 7
LEVELS = (10, 20, 30)


def opinions(world, seed):
    """Re-read the first seven fitting queries, retaining the original world.

    A shared source inherits the systematic fault but draws new individual
    errors. In the half condition, sharing is fixed for the entire episode.
    Paired genuine inversions and faults have identical secondary noise.
    """
    def rng(part):
        return np.random.default_rng([88941, seed, part])

    clean, family, twin = world['clean'], world['family'], world['twin']
    n = len(family)
    fault = np.flatnonzero((family == 4) & (twin >= 0))
    inverted = twin[fault]

    # Stratify separately within each family, without using primary error
    # levels. Assign paired rows together, even in a partial final batch.
    levels = np.empty(n, dtype=np.int8)
    shuffle = rng(0)
    for f in range(5):
        rows = shuffle.permutation(np.flatnonzero((family == f) & (twin < 0)))
        if f == 1:
            rows = np.concatenate((shuffle.permutation(inverted), rows))
        levels[rows] = np.resize(shuffle.permutation(LEVELS), len(rows))
    levels[fault] = levels[inverted]
    errors = rng(1).integers(100, size=(n, CHECKS), dtype=np.int8) < levels[:, None]
    errors[fault] = errors[inverted]
    independent = clean[:, :CHECKS] ^ errors
    shared = independent.copy()
    shared[fault] ^= 1
    half = independent.copy()
    source = rng(2)
    count = (len(fault) + int(source.integers(2))) // 2
    half[source.permutation(fault)[:count]] ^= 1

    future = clean[:, EVIDENCE:EVIDENCE+FEEDBACK]
    feedback = future ^ (rng(3).integers(100, size=future.shape, dtype=np.int8) < 10)
    return dict(independent=independent, shared=shared, half=half,
                level=levels, feedback=feedback)
