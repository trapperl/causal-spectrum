"""A detachable linear ranker for 122. No simulator, routes or word labels here."""
import numpy as np


# Each column describes the probability given to the desired occupancy.
BASE = ('log_gap', 'squared_gap', 'floor_gap', 'extreme', 'surprise', 'uncertainty',
        'unchanged', 'log_rank', 'squared_rank', 'log_bin', 'veto')
HISTORY = ('parent_log', 'parent_squared', 'parent_extreme', 'parent_rank')
NAMES = BASE + HISTORY


def measures(guess, children, goal, remaining):
    """Vectorized across children. The cutoff comparison uses total horizon from parent."""
    wanted = goal == 1
    q = np.where(wanted, guess, 1.-guess)
    log = -np.log(np.clip(q, 1e-6, 1.))
    total = log.sum((1, 2))
    # Nearest development knot, with ties toward shorter times.
    h = remaining+1
    floor = 1e-6 if h <= 12 else 1e-4 if h <= 20 else .001
    clipped = -np.log(np.clip(q, floor, 1.)).sum((1, 2))
    return np.column_stack((total, ((guess-wanted)**2).sum((1, 2)), clipped,
                            (log+np.log(.001)).clip(min=0).sum((1, 2)),
                            (log+np.log(.1)).clip(min=0).sum((1, 2)),
                            (guess*(1.-guess)).sum((1, 2)),
                            ((children == 1) != wanted).sum((1, 2)),
                            (q <= 0.).sum((1, 2))))


def features(values, history):
    """Rows arrive sorted by word. Relative ranks share a tie for equal losses."""
    n = len(values)
    ordered = np.sort(values, axis=0)
    scale = np.maximum(1., values.std(axis=0))
    gap = (values-ordered[min(7, n-1)]) / scale
    ranks = [np.searchsorted(ordered[:, j], values[:, j]) for j in (0, 1)]
    current = np.column_stack((gap[:, :7], *(r / 8 for r in ranks),
                               ranks[0] >= 8, gap[:, 7]))
    return np.column_stack((current, history)), current[:, [0, 1, 3, 7]]


def design(x, remaining, temporal=True):
    """A common slope and a linear correction with time remaining."""
    active = x if temporal else x[:, :len(BASE)]
    h = (np.clip(np.asarray(remaining, dtype=float), 1, 20)-10.)/10.
    h = np.broadcast_to(h, (len(x),))[:, None]
    return np.column_stack((np.ones(len(x)), h, active, active*h))


def fit(x, remaining, labels, temporal=True, *, weights=None):
    """Ridge logistic regression by iteratively reweighted normal equations."""
    a = design(x, remaining, temporal)
    y = np.asarray(labels, dtype=float)
    if y.shape != (len(x),) or not np.isin(y, [0., 1.]).all() or not 0 < y.sum() < len(x):
        raise ValueError('Need positive and negative training examples')
    w = np.ones_like(y) if weights is None else np.asarray(weights)
    if w.shape != y.shape or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Invalid training weights")
    reg = np.eye(a.shape[1])*16.
    reg[0, 0] = .01
    beta = np.zeros(a.shape[1])
    for _ in range(40):
        p = 1./(1.+np.exp(-(a@beta).clip(-40., 40.)))
        curvature = a.T @ (a*(w*p*(1-p))[:, None]) + reg
        delta = np.linalg.solve(curvature, a.T@(w*(y-p)) - reg@beta)
        beta += delta
        if np.abs(delta).max() < 1e-9:
            break
    else:
        raise ValueError('Ranker fit did not converge')
    return dict(temporal=temporal, rows=len(y), positives=int(y.sum()),
                weights=beta.tolist())


def loss(model, x, remaining):
    """Lower is better. Sorting logits avoids rounding very small probabilities."""
    return -(design(x, remaining, model['temporal'])@np.asarray(model['weights']))
