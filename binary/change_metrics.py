"""Score four possible histories, keeping unanswered cases in a separate column."""
import numpy as np


def _counts(matrix):
    # Only answered episodes contribute to any measure of correctness.
    answered = matrix[:, :4]
    actual, pred = np.indices((4, 4))
    past = actual // 2 == pred // 2
    change = actual % 2 == pred % 2
    # A mistake on BOTH bits cancels when inferring the current state.
    present = past == change
    correct = int(answered.trace())
    return dict(n=int(matrix.sum()), correct=correct,
                wrong=int(answered.sum()) - correct, withheld=int(matrix[:, 4].sum()),
                past_correct=int(answered[past].sum()),
                change_correct=int(answered[change].sum()),
                present_correct=int(answered[present].sum()), matrix=matrix.tolist())


def score(truth, chosen):
    """Rows encode 2 * initial_error + changed. Columns use 0, 1, 2, 3, -1.

    The true and predicted present disagreement with the provisional guess
    are each the XOR of their two history bits. A prediction of -1 abstains.
    """
    truth, chosen = np.asarray(truth), np.asarray(chosen)
    if truth.ndim != 1 or chosen.shape != truth.shape:
        raise ValueError('Expected equal-length vectors')
    for v, low in ((truth, 0), (chosen, -1)):
        if v.size and (v.dtype.kind not in 'iu' or (v < low).any() or (v > 3).any()):
            raise ValueError('Invalid history code')
    rows = truth.astype(np.int64)
    cols = chosen.astype(np.int64)
    cols[cols == -1] = 4
    return _counts(np.bincount(5 * rows + cols, minlength=20).reshape(4, 5))


def _checked_matrix(row):
    matrix = np.asarray(row.get('matrix'))
    if (matrix.shape != (4, 5) or matrix.dtype.kind not in 'iu'
            or (matrix < 0).any() or _counts(matrix) != row):
        raise ValueError('Expected a score consistent with its 4 by 5 matrix')
    return matrix


def merge(total, row):
    """Accumulate a score in place, starting from {}, without sharing rows."""
    matrix = _checked_matrix(row)
    if total:
        matrix = _checked_matrix(total) + matrix
    total.update(_counts(matrix))
    return total
