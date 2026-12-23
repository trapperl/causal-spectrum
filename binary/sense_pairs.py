"""Compare predictions on matched histories differing in one latent factor."""
import numpy as np


def summarize(factors, groups, predictions):
    """Score one unordered edge per group and setting of the other two factors.

    Factors are vision, audio and touch. Predictions are selector and parity.
    A pair with either endpoint withheld (-1) is unresolved, even if both
    endpoints abstain. In change_changed and similar counts the first word
    describes the expected response and the second describes the prediction.
    """
    factors, groups, predictions = map(np.asarray, (factors, groups, predictions))
    if (factors.ndim != 2 or factors.shape[1] != 3 or not len(factors)
            or factors.dtype.kind not in 'iub' or not np.isin(factors, [0, 1]).all()):
        raise ValueError('Expected a nonempty matrix of three binary factors')
    if groups.shape != (len(factors),) or groups.dtype.kind not in 'iu':
        raise ValueError('Expected one integer group identifier per row')
    if (predictions.shape != (len(factors), 2) or predictions.dtype.kind not in 'iub'
            or not ((predictions == -1) | (predictions == 0) | (predictions == 1)).all()):
        raise ValueError('Expected two predictions per row with values -1, 0 or 1')

    v, a, t = factors.astype(np.uint8, copy=False).T
    code = 4*v + 2*a + t
    order = np.lexsort((code, groups))
    if (not (np.unique(groups, return_counts=True)[1] == 8).all()
            or not (code[order].reshape(-1, 8) == np.arange(8)).all()):
        raise ValueError('Each group must contain every factor combination once')
    rows = order.reshape(-1, 8)

    truth = np.column_stack([np.where(v == 0, a, t), v ^ a ^ t])
    report = {}
    for col, label in enumerate(('selector', 'parity')):
        report[label] = {}
        for mask, sense in ((4, 'vision'), (2, 'audio'), (1, 'touch')):
            low = np.flatnonzero((np.arange(8) & mask) == 0)
            i, j = rows[:, low], rows[:, low | mask]
            p, q = predictions[i, col], predictions[j, col]
            x, y = truth[i, col], truth[j, col]
            known = (p >= 0) & (q >= 0)
            stats = dict(pairs=i.size, both_right=int(((p == x) & (q == y)).sum()),
                         unresolved=int((~known).sum()))
            for expected, subset in (('change', x != y), ('steady', x == y)):
                stats['expected_' + expected] = int(subset.sum())
                stats[expected + '_changed'] = int((subset & known & (p != q)).sum())
                stats[expected + '_steady'] = int((subset & known & (p == q)).sum())
                stats[expected + '_unresolved'] = int((subset & ~known).sum())
            report[label][sense] = stats
    return report
