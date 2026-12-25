"""136. Two-fold checks using only the directions the learner has already read.

The fifth board may have been chosen adaptively. Scores on these readings are
features for the selector, not independent validation or calibrated likelihoods.
The count alternative deliberately omits 135's cluster veto, so disagreement
can remain visible even when the full fallback uses the original decoder.
"""
import numpy as np

import except135
import table130 as model


_Y, _X = np.indices((24, 24))
_FOLD = (_Y+_X) % 2
_AXIS = (_Y//2 + _X//2) % 2
_HIDE = _AXIS[..., None] == np.arange(2)
NAMES = ('hold_tests', 'hold_eligible', 'hold_original_wrong', 'hold_count_wrong',
         'hold_original_only', 'hold_count_only', 'hold_original_abs',
         'hold_count_abs', 'hold_advantage')


def _fold(known, positive, fold):
    """Remove one sign at each paired site on one color of the checkerboard."""
    select = known.all(-1) & (_FOLD == fold)
    held = select[..., None] & _HIDE
    k = known & ~held
    return held, k, positive & k


def _predict(k, x, table):
    """Read only the reduced context. Both decoders share the frozen sign tables."""
    old, raw = model.infer(k, x, table)
    paired, _, info = except135.evidence(k, x)
    use = info['eligible']
    count = old.copy()
    if use.any():
        rate = model.rounded(model.Q*info['minority'][use], info['pairs'][use])
        default = np.where(info['majority'][use], model.Q-rate, rate)
        measured = x[use, ..., 0] ^ x[use, ..., 1]
        d = np.where(paired[use], measured*model.Q, default[:, None, None])
        evidence = np.concatenate((raw[use], d[..., None]), axis=-1)
        coupled = model.couple(evidence).clip(1, model.Q-1)
        count[use] = np.where(k[use], x[use]*model.Q, coupled)
    return old, count, use


def features(known, positive, table):
    """Predict each paired site's withheld sign once, retaining its other sign.

    Tests and errors are counts. The two "only" fields count cases where only
    that strategy was correct. Scores use absolute probability error in 1/4096
    units, summed then divided by 64. The signed advantage uses division by
    128 and an offset of 18,432. All three round to nearest even. Each output
    is in [0, 36,864], since there are at most 576 held-out signs per world.
    """
    if known.ndim != 4:
        raise ValueError('Expected observations with a batch axis')
    model.fields(known, positive)  # Reject unmeasured positives before masking.
    totals = np.zeros((8, len(known)), dtype=np.int64)
    for fold in (0, 1):
        held, k, x = _fold(known, positive, fold)
        old, count, use = _predict(k, x, table)
        bad_old = (old >= model.Q//2) != positive
        bad_count = (count >= model.Q//2) != positive
        labels = positive*model.Q
        for i, term in enumerate((held, held & use[:, None, None, None],
                                  held & bad_old, held & bad_count,
                                  held & ~bad_old & bad_count, held & bad_old & ~bad_count,
                                  held*np.abs(labels-old), held*np.abs(labels-count))):
            totals[i] += term.sum((1, 2, 3), dtype=np.int64)
    advantage = model.rounded(576*model.Q+totals[6]-totals[7], 128)
    totals[6:] = model.rounded(totals[6:], 64)
    return dict(zip(NAMES, (*totals, advantage), strict=True))
