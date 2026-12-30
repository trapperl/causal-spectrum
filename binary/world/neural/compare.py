"""Direct comparison in each arm's own frozen target space. No gradients."""
import numpy as np

if __package__:
    from .data import windows
else:
    from data import windows


def _unit(x):
    x = np.asarray(x, np.float64)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite representation')
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def _match(p, y):
    margin = ((p[::2] - p[1::2])*(y[::2] - y[1::2])).sum(-1)
    return np.where(margin > 1e-12, 1., np.where(margin < -1e-12, 0., .5))


def accumulate(tally, batch, predict):
    """Two ordered windows per source. Odd source counts are intentional."""
    n = len(batch[0])
    if not 0 < n <= 24 or n % 2:
        raise ValueError('expected whole pairs of windows')
    out = predict(batch, 'full')
    p, y, carry = (_unit(out[key]) for key in ('pred', 'target', 'carry'))
    if p.shape != (n, 3, 128) or y.shape != p.shape or carry.shape != (n, 2, 128):
        raise ValueError('invalid prediction shape')
    valid = np.ones((n, 3), bool)
    valid[:, 2] = batch[2].any(1)
    loss = np.clip(1 - (p*y).sum(-1), 0., 2.)
    scores = _match(p[:, :2], y[:, :2])
    keep = _match(carry, y[:, :2])
    for k, values in [('loss', (loss*valid).sum(0)), ('n', valid.sum(0)),
                      ('matches', scores.sum(0)), ('carry', keep.sum(0)),
                      ('ties', (scores == .5).sum(0))]:
        tally[k] = (values + tally.get(k, 0)).tolist()


def summary(tally):
    n = np.array(tally['n'])
    count = int(n[0]//2)
    if count < 1 or n[1] != 2*count:
        raise ValueError('incomplete predictions')
    loss = [v/c if c else None for v, c in zip(tally['loss'], tally['n'])]
    return dict(records=count, loss=float(sum(tally['loss'])/n.sum()),
                image_loss=loss[0], sound_loss=loss[1], caption_loss=loss[2],
                caption_records=int(n[2]//2),
                image_match=tally['matches'][0]/count, image_carry=tally['carry'][0]/count,
                sound_match=tally['matches'][1]/count, sound_carry=tally['carry'][1]/count,
                image_ties=tally['ties'][0], sound_ties=tally['ties'][1])


def evaluate(tape, start, stop, predict, check=lambda: None):
    tally = {}
    for i in range(start, stop, 8):
        rows = [windows(tape.read(j), np.array([0, 24]), np.array([8, 8]))
                for j in range(i, min(i+8, stop))]
        accumulate(tally, tuple(np.concatenate(x) for x in zip(*rows)), predict)
        check()
    result = summary(tally)
    if result['records'] != stop-start:
        raise ValueError('incomplete comparison')
    return result
