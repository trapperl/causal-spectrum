"""Frozen two-way assignment. Every uncertainty calculation uses source pairs."""
import math

import numpy as np

if __package__:
    from .data import HORIZONS, windows
else:
    from data import HORIZONS, windows


CUTS = ('no_memory', 'no_children', 'no_caption', 'no_sound', 'no_image', 'degraded')
SENSORS = ('image', 'sound')
EPS = 1e-12


def _check(ok):
    if not ok:
        raise ValueError('invalid frozen evaluation')


def _unit(x, channels):
    x = np.asarray(x, dtype=np.float64)
    _check(x.shape == (16, channels, 128) and np.isfinite(x).all())
    return x / np.maximum(EPS, np.linalg.norm(x, axis=-1, keepdims=True))


def _dot(x, y):
    return np.sum(x*y, axis=-1).clip(-1, 1)


def _credit(pred, target, a, b):
    # (p_a.y_a + p_b.y_b) - (p_a.y_b + p_b.y_a). Identical forecasts
    # or targets give exactly zero. Scores use half-point units.
    margin = ((pred[a] - pred[b]) * (target[a] - target[b])).sum(axis=-1)
    return np.where(margin > EPS, 2, np.where(margin < -EPS, 0, 1))


def _add(tally, key, rows):
    # Keep the four independent pairs separate even inside accelerated batches.
    tally.setdefault(key, []).extend(rows.reshape(4, -1).tolist())


def _assign(tally, name, pred, target, have, novel=None, depth=None):
    # A0, A24, B0, B24 are adjacent in memory for each pair (A, B).
    for direction, left, right in [('within', (0, 2), (1, 3)),
                                   ('cross', (0, 1), (2, 3))]:
        first = np.arange(0, 16, 4)[:, None]
        a, b = first + left, first + right
        for i, sensor in enumerate(SENSORS):
            key = direction + '_' + sensor
            y, p = target[:, i], pred[:, i]
            _add(tally, name + '/' + key, _credit(p, y, a, b))
            if novel is not None:
                # The enhanced mask is applied identically to both arms later.
                _add(tally, 'novel/' + key, novel[a, i] & novel[b, i])
                _add(tally, 'recursive/' + key, (depth[a, i] >= 2) & (depth[b, i] >= 2))
                _add(tally, 'vary_target/' + key, np.linalg.norm(y[a]-y[b], axis=-1) > EPS)
                _add(tally, 'vary_prediction/' + key, np.linalg.norm(p[a]-p[b], axis=-1) > EPS)
    if pred.shape[1] == 3:
        a = np.arange(0, 16, 4)
        b = a + 2
        points = _credit(pred[:, 2], target[:, 2], a, b)
        _add(tally, name + '/cross_caption', np.where(have[a] & have[b], points, -1))


def score_group(records, predict, tally):
    """Append eight records in order. The caller freezes all parameters."""
    _check(len(records) == 8 and all(len(r[0]) >= 40 + max(HORIZONS) for r in records))
    part = {}
    for h in HORIZONS:
        chunks = [windows(r, np.array([0, 24]), np.array([h, h])) for r in records]
        batch = tuple(np.concatenate(col) for col in zip(*chunks))
        have = np.any(batch[2] != 0, axis=1)
        # Lock both candidates, both times and both predictions before scoring.
        result = predict(tuple(x.copy() for x in batch), 'full')
        p = _unit(result['pred'], 3)
        y = _unit(result['target'], 3)
        carry = _unit(result['carry'], 2)
        novel = depth = None
        if h == 8:
            novel = np.asarray(result['novel'])
            depth = np.asarray(result['depth'])
            _check(novel.shape == depth.shape == (16, 2) and novel.dtype == np.bool_
                   and np.issubdtype(depth.dtype, np.integer) and (depth >= 0).all())
            for i, sensor in enumerate(SENSORS):
                _add(part, 'depth/' + sensor, depth[:, i])
                _add(part, 'novel_sites/' + sensor, novel[:, i])
                _add(part, 'distance/' + sensor, 1 - _dot(p[:, i], y[:, i]))
                _add(part, 'carry_distance/' + sensor, 1 - _dot(carry[:, i], y[:, i]))
        _assign(part, f'h{h}', p, y, have, novel, depth)
        _assign(part, f'carry{h}', carry, y, have)
        if h == 8:
            for mode in CUTS:
                alt = predict(tuple(x.copy() for x in batch), mode)
                # Perturb only the visible path. Never replace the targets.
                _check(np.array_equal(alt['target'], result['target']))
                _assign(part, mode, _unit(alt['pred'], 3), y, have)
    if tally:
        _check(part.keys() == tally.keys())
    for key, rows in part.items():
        tally.setdefault(key, []).extend(rows)


def _stats(values, mask):
    # Within each pair, average all its eligible assignments first. Compute
    # differences before aggregating to preserve matching of both arms.
    size = mask.sum(axis=1)
    active = size > 0
    x = np.where(mask, values, 0).sum(axis=1)[active] / size[active]
    n = len(x)
    mean = float(x.mean()) if n else None
    ci = 1.96 * float(x.std(ddof=1)) / math.sqrt(n) if n >= 2 else None
    return dict(mean=mean, pairs=n, cases=int(size.sum()),
                lo95=mean-ci if ci is not None else None,
                hi95=mean+ci if ci is not None else None)


def _rows(tally, mode, direction, sensor):
    if sensor == 'joint':
        return np.concatenate([_rows(tally, mode, direction, s) for s in SENSORS], axis=1)
    return np.asarray(tally[mode + '/' + direction + '_' + sensor])


def _compare(ref, enhanced, direction, sensor, h=8, subset=None):
    def rows(arm, mode):
        return _rows(arm, mode, direction, sensor)
    a, b = rows(ref, f'h{h}'), rows(enhanced, f'h{h}')
    _check(a.shape == b.shape and np.array_equal(a >= 0, b >= 0))
    valid = a >= 0
    if subset:
        valid &= rows(enhanced, subset)
    result = {
        'reference': _stats(a / 2, valid),
        'enhanced': _stats(b / 2, valid),
        'reference_ties': int(((a == 1) & valid).sum()),
        'enhanced_ties': int(((b == 1) & valid).sum()),
        'enhanced_minus_reference': _stats((b - a) / 2, valid),
    }
    if sensor != 'caption':
        for name, arm, score in [('reference', ref, a), ('enhanced', enhanced, b)]:
            carry = rows(arm, f'carry{h}')
            result[name + '_carry'] = _stats(carry / 2, valid)
            result[name + '_minus_carry'] = _stats((score - carry) / 2, valid)
    if h == 8:
        # Positive differences mean the intact model did better.
        modes = CUTS if not subset else ('no_memory', 'no_children')
        result['enhanced_minus_cut'] = {
            mode: _stats((b - rows(enhanced, mode)) / 2, valid) for mode in modes}
        if not subset:
            result['reference_minus_cut'] = {
                mode: _stats((a - rows(ref, mode)) / 2, valid) for mode in CUTS}
    return result


def _diagnostics(arm):
    out = {}
    for sensor in SENSORS:
        depth = np.asarray(arm['depth/' + sensor])
        diag = dict(sites=int(depth.size), used=int((depth > 0).sum()),
                    recursive=int((depth >= 2).sum()), max_depth=int(depth.max()),
                    novel=int(np.sum(arm['novel_sites/' + sensor])),
                    cosine_distance=float(np.mean(arm['distance/' + sensor])),
                    carry_cosine_distance=float(np.mean(arm['carry_distance/' + sensor])))
        for direction in ('within', 'cross'):
            for mode in ('vary_target', 'vary_prediction'):
                diag[direction + '_' + mode] = int(_rows(arm, mode, direction, sensor).sum())
        out[sensor] = diag
    return out


def summary(baseline, enhanced):
    """Return aggregates only. The tally arrays remain local to the runner."""
    _check(baseline and baseline.keys() == enhanced.keys())
    sizes = {len(rows) for arm in (baseline, enhanced) for rows in arm.values()}
    _check(len(sizes) == 1 and 0 < min(sizes) <= 200)

    def block(direction, h=8, subset=None):
        sensors = (*SENSORS, 'joint')
        if direction == 'cross' and subset is None:
            sensors = (*sensors, 'caption')
        return {s: _compare(baseline, enhanced, direction, s, h, subset) for s in sensors}

    return dict(
        pairs=min(sizes),
        units='0 to 1, ties 0.5, equal weight per eligible recording pair',
        intervals='paired normal 95% across recording pairs, absent below two pairs',
        primary=block('within'),
        cross=block('cross'),
        other_horizons={str(h): dict(within=block('within', h), cross=block('cross', h))
                        for h in HORIZONS if h != 8},
        subset_rule='both sites eligible in enhanced, same mask for reference',
        novel=block('within', subset='novel'),
        recursive=block('within', subset='recursive'),
        diagnostics=dict(reference=_diagnostics(baseline), enhanced=_diagnostics(enhanced)))
