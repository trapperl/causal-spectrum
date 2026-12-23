"""008. Learn the risk of each proposed row and the value of another question."""
from functools import lru_cache
import numpy as np

from bound_bank import library
from bound_policy import PRICE, UNRESOLVED, WRONG
from bound_search import DEMOS, PROBES

ROWS = 16
SCALE = 10000
LIMIT = UNRESOLVED * SCALE // WRONG
# Pool rare row groups toward their parent with 48 row observations of weight.
ROW_WEIGHT = 48
BOOK_WEIGHT = 8


@lru_cache(maxsize=1)
def context_kernel():
    """One step from a row/value event through a behavior to another row.

    Each of the 25,711 distinct behaviors votes once. Pack the incidence
    matrix to count intersections exactly without a large dense product.
    An impossible observation contributes an uninformative uniform vote.
    """
    table = library()[0]
    events = (table.T[:, None, :] == np.arange(4)[None, :, None]).reshape(256, -1)
    packed = np.packbits(events, axis=1)
    kernel = np.full((256, 256), SCALE//4, np.int64)
    for i, row in enumerate(packed):
        count = int(events[i].sum())
        if count:
            both = np.bitwise_count(row & packed).sum(axis=1, dtype=np.int64)
            kernel[i] = (both*SCALE + count//2)//count
    kernel.setflags(write=False)
    return kernel


def geometry(public, h):
    """Average conditional support for the current prediction on each prefix."""
    kernel = context_kernel()
    n = len(h['hidden'])
    index = np.arange(n)
    # Only read labels of demos and then each paid question, in order.
    total = np.zeros((n, 256), np.int64)

    def add(q):
        total[:] += kernel[4*q + public['observed'][index, q]]

    for q in public['demos'].T:
        add(q)
    out = np.empty_like(h['pred'])
    for t in range(PROBES+1):
        if t:
            add(h['picks'][:, t-1])
        ids = 4*h['hidden'] + h['pred'][:, t]
        out[:, t] = np.take_along_axis(total, ids, axis=1)//(DEMOS+t)
    return out


def row_features(h, use_geometry):
    """Nested partitions from fit quality to the row-specific context."""
    def share(k, total):
        return 5*h[k]//h[total][:, :, None]  # bucket 5 means unanimous

    yield np.minimum(4, h['best'])[:, :, None], 5
    yield share('votes', 'count'), 6
    yield share('near_votes', 'near_count'), 6
    yield (h['winner'] >= library()[1])[:, :, None], 2
    yield (h['count'] == 1)[:, :, None], 2
    if use_geometry:
        yield np.searchsorted([2500, 3750, 5000], h['geometry'], side='right'), 4


def _codes(features, shape):
    """Append digits to a mixed-radix code with one root per prefix."""
    z = np.broadcast_to(np.arange(shape[1]).reshape(1, -1, 1), shape)
    size = shape[1]
    yield z, size
    for digit, radix in features:
        z = z*radix + digit
        size *= radix
        yield z, size


def fit_risk(h, errors, use_geometry=True):
    """Estimate error probabilities in basis points on training workbooks only."""
    labels = errors.ravel().astype(np.int64)
    for z, size in _codes(row_features(h, use_geometry), errors.shape):
        counts = np.bincount(z.ravel(), minlength=size)
        missed = np.bincount(z.ravel()[labels == 1], minlength=size)
        if size == errors.shape[1]:
            risk = (SCALE*(missed+1))//(counts+2)
        else:
            parent = np.repeat(risk, size//len(risk))
            risk = (SCALE*missed + ROW_WEIGHT*parent)//(counts + ROW_WEIGHT)
    return risk


def predict_risk(h, model, use_geometry=True):
    # Only the finest partition is needed once the risk table is frozen.
    z, size = tuple(_codes(row_features(h, use_geometry), h['pred'].shape))[-1]
    if len(model) != size:
        raise ValueError('Risk table has incompatible partitions')
    return model[z]


def accept(risk, whole=False):
    """A whole submission commits to the same finalist as the row policy."""
    if whole:
        yes = risk.sum(axis=2, keepdims=True) <= LIMIT*ROWS
        return np.broadcast_to(yes, risk.shape)
    return risk <= LIMIT


def cost16(mask, errors):
    """16 times the terminal cost, excluding questions."""
    return WRONG*(mask & errors).sum(axis=-1) + UNRESOLVED*(~mask).sum(axis=-1)


def stop_states(h, risk, mask):
    # Group books by the estimated cost of stopping, then whether any
    # accessible row splits the leaders, and the number of fit errors.
    expected = np.where(mask, WRONG*risk, UNRESOLVED*SCALE).sum(axis=2)
    band = np.minimum(expected//(5*SCALE*ROWS), 6)
    return (band*2 + h['split'])*4 + np.minimum(h['best'], 3)


def fit_stop(states, realized):
    """Backward induction on separate development books. Estimate savings
    from one more question and subsequent optimal actions, pooling sparse
    states toward the mean saving within their cost band.
    """
    policy = np.zeros((PROBES+1, 7*8), bool)
    future = realized[:, -1]
    for t in range(PROBES-1, -1, -1):
        code = states[:, t]
        diff = realized[:, t] - (future + PRICE*ROWS)
        totals = np.zeros(policy.shape[1], np.int64)
        np.add.at(totals, code, diff)
        counts = np.bincount(code, minlength=len(totals))
        sums = np.repeat(totals.reshape(-1, 8).sum(axis=1), 8)
        sizes = np.repeat(counts.reshape(-1, 8).sum(axis=1), 8)
        # Positive expected savings justify continuing. Stop on ties.
        policy[t] = totals*sizes + BOOK_WEIGHT*sums > 0
        future = np.where(policy[t, code], future + PRICE*ROWS, realized[:, t])
    return policy


def decide(policy, states):
    """The first stop cannot depend on a later query."""
    wait = policy[np.arange(PROBES+1), states]
    if wait[:, -1].any():
        raise ValueError('Cannot wait beyond the budget')
    return (~wait).argmax(axis=1)


def fixed(mask, errors):
    """Best fixed count on development books, with ties going to fewer reads."""
    return int((cost16(mask, errors) + PRICE*ROWS*np.arange(PROBES+1)).sum(axis=0).argmin())


def masks(h, models):
    risk = predict_risk(h, models['local'])
    plain = predict_risk(h, models['no_geometry'], False)
    agreement = WRONG*h['votes'] >= (WRONG-UNRESOLVED)*h['count'][:, :, None]
    return dict(local=(risk, accept(risk)), whole=(risk, accept(risk, True)),
                no_geometry=(plain, accept(plain)), agreement=(None, agreement),
                always=(None, np.ones_like(agreement)))


def develop(h, models, errors):
    """Fit stopping separately for each method, holding the row models fixed."""
    policies, budgets = {}, {}
    for name, (risk, mask) in masks(h, models).items():
        if risk is not None:
            policies[name] = fit_stop(stop_states(h, risk, mask), cost16(mask, errors))
        if name != 'no_geometry':
            budgets[name] = fixed(mask, errors)
    return policies, budgets


def actions(h, models, policies, budgets, priority):
    """Decide before the evaluator sees truth. A full mask submits the recipe."""
    choices = {}
    idx = np.arange(len(priority))
    for name, (risk, mask) in masks(h, models).items():
        if risk is not None:
            t = decide(policies[name], stop_states(h, risk, mask))
            choices[name] = (t, mask[idx, t])
        if name in budgets:
            t = np.full(len(idx), budgets[name], np.int64)
            key = name if risk is None else name+'_fixed'
            choices[key] = (t, mask[idx, t])
    stop, selected = choices['local']
    choices['random'] = (stop, priority < selected.sum(axis=1, keepdims=True))
    choices['decline'] = (np.zeros_like(stop), np.zeros_like(selected))
    return choices
