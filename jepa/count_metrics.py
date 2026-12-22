"""Score a fitted partition without using evaluation labels to name clusters."""
import numpy as np


def _counts(truth, pred):
    truth, pred = np.asarray(truth), np.asarray(pred)
    if truth.ndim != 1 or truth.shape != pred.shape or not truth.size:
        raise ValueError('Expected two nonempty, equally sized vectors of labels')
    groups, rows = np.unique(pred, return_inverse=True)
    labels, cols = np.unique(truth, return_inverse=True)
    table = np.zeros((len(groups), len(labels)), dtype=np.int64)
    np.add.at(table, (rows, cols), 1)
    return groups, labels, table


def _adjusted_rand(table):
    """Chance-corrected pair agreement with the denominator cleared."""
    def pairs(n):
        return int((n * (n - 1) // 2).sum())

    total = pairs(table.sum())
    shared = pairs(table)
    predicted = pairs(table.sum(axis=1))
    actual = pairs(table.sum(axis=0))
    numerator = 2 * (total * shared - predicted * actual)
    denominator = total * (predicted + actual) - 2 * predicted * actual
    # Identical trivial partitions have either all pairs together or none.
    return numerator / denominator if denominator else 1.0


def score(train_truth, test_truth, train_pred, test_pred):
    """Report held-out adjusted Rand index and training-mapped accuracy (%).

    Multiple clusters can map to the same outcome. Ties pick the smallest
    outcome ID. A cluster absent from training receives no accuracy credit.
    """
    groups, labels, train = _counts(train_truth, train_pred)
    mapping = dict(zip(groups, labels[train.argmax(axis=1)]))
    _, _, test = _counts(test_truth, test_pred)
    correct = sum(mapping.get(g) == y for g, y in zip(test_pred, test_truth))
    return dict(ari=_adjusted_rand(test), accuracy=float(100 * correct / len(test_truth)))
