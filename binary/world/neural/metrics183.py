"""Common feature-space scores for the two ordered windows per recording.

Inputs are fixed features, with no per-arm normalization or fitted scoring
parameters. Only per-record scores are retained. The caller selects the
predeclared primary round. Scores from other rounds are descriptive.
"""
import numpy as np


CHANNELS = ('image', 'sound')
WIDTHS = (192, 32)
METHODS = ('carry', 'mean', 'reference', 'enhanced')
CARRY, MEAN, REFERENCE, ENHANCED = range(4)
DRAWS = 2000
SEED = 183


def _scores(target, prediction):
    # The swapped cost minus the ordered cost has the sign of this dot
    # product. Keep the scale of the features for both matching and MSE.
    delta = prediction[::2] - prediction[1::2]
    margin = (delta * (target[::2] - target[1::2])).sum(axis=1)
    match = np.where(margin > 1e-12, 1., np.where(margin < -1e-12, 0., .5))
    mse = np.square(prediction - target).reshape(len(match), -1).mean(axis=1)
    return np.stack((match, mse), axis=-1)


def _bootstrap(rows):
    """Draw each recording with both windows, both channels and all methods.

    Resample the small score array in blocks, never the original features.
    Keep match totals as exact half-points until after paired subtraction,
    so a zero AV margin cannot round up through the strict CI gate.
    """
    rng = np.random.default_rng(SEED)
    result = np.empty((DRAWS, *rows.shape[1:]), dtype=np.float64)
    for start in range(0, DRAWS, 128):
        block = result[start:start+128]
        indices = rng.integers(len(rows), size=(len(block), len(rows)))
        block[:] = rows[indices].sum(axis=1)
        block[..., 1] /= len(rows)
    return result


def _interval(draws):
    return np.percentile(draws, (2.5, 97.5)).tolist()


def _skill(mse, baseline):
    # A zero-error baseline leaves no relative improvement to measure.
    return float(1 - mse / baseline) if baseline > 0 else None


def _gain(matches, draws):
    return dict(match_gain=float((matches[:, ENHANCED] - matches[:, REFERENCE]).mean()),
                match_gain_ci95=_interval((draws[:, ENHANCED] - draws[:, REFERENCE]) / len(matches)))


def _rates(matches, draws, method):
    return dict(match=float(matches[:, method].mean()),
                margin_vs_carry=float((matches[:, method] - matches[:, CARRY]).mean()),
                margin_vs_carry_ci95=_interval((draws[:, method] - draws[:, CARRY]) / len(matches)))


def _channel(rows, draws):
    matches, errors = rows[..., 0], rows[..., 1]
    match_draws, error_draws = draws[..., 0], draws[..., 1]
    mse = errors.mean(axis=0)
    result = {}
    for i, name in enumerate(METHODS):
        stats = _rates(matches, match_draws, i)
        stats.update(ties=int((matches[:, i] == .5).sum()), mse=float(mse[i]),
                     margin_vs_mean=float((matches[:, i] - matches[:, MEAN]).mean()),
                     skill_vs_carry=_skill(mse[i], mse[CARRY]),
                     skill_vs_mean=_skill(mse[i], mse[MEAN]))
        if i in (REFERENCE, ENHANCED):
            # Do not silently discard samples in which carry is perfect.
            base = error_draws[:, CARRY]
            stats['skill_vs_carry_ci95'] = (_interval(1 - error_draws[:, i] / base)
                                            if np.all(base > 0) else None)
        result[name] = stats
    gain = _gain(matches, match_draws)
    # Negative MSE differences favor the enhanced arm.
    gain.update(mse_difference=float(mse[ENHANCED] - mse[REFERENCE]),
                mse_difference_ci95=_interval(error_draws[:, ENHANCED] - error_draws[:, REFERENCE]))
    result['enhanced_vs_reference'] = gain
    return result


def _passes(channel, name):
    model = channel[name]
    return (model['margin_vs_carry'] >= .03 and channel['carry']['mse'] > 0
            and model['mse'] <= .95 * channel['carry']['mse']
            and model['mse'] < channel['mean']['mse'])


class Panel:
    def __init__(self):
        self._batches = []

    def add(self, target, carry, mean, reference, enhanced):
        """Each input is an (image, sound) pair in identical window order."""
        values = (target, carry, mean, reference, enhanced)
        if any(len(v) != 2 for v in values):
            raise ValueError('expected image and sound')
        n = len(target[0])
        if n == 0 or n % 2:
            raise ValueError('expected complete pairs of windows')
        batch = []
        with np.errstate(over='raise', invalid='raise'):
            for k, width in enumerate(WIDTHS):
                arrays = [np.asarray(v[k]) for v in values]
                if any(a.shape != (n, width) or a.dtype.kind not in 'iuf'
                       or not np.isfinite(a).all() for a in arrays):
                    raise ValueError('invalid panel features')
                y, *predictions = (a.astype(np.float64, copy=False) for a in arrays)
                batch.append(np.stack([_scores(y, p) for p in predictions], axis=1))
        self._batches.append(np.stack(batch, axis=1))

    def summary(self):
        if not self._batches:
            raise ValueError('empty panel')
        # Axes are recording, channel, method, and (match, squared error).
        rows = np.concatenate(self._batches)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            draws = _bootstrap(rows)
            channels = {name: _channel(rows[:, k], draws[:, k])
                        for k, name in enumerate(CHANNELS)}
            matches = rows[..., 0].mean(axis=1)
            sampled = draws[..., 0].mean(axis=1)
            av = {METHODS[i]: _rates(matches, sampled, i) for i in (REFERENCE, ENHANCED)}
            av['enhanced_vs_reference'] = _gain(matches, sampled)
        passes = {name: all(_passes(c, name) for c in channels.values())
                  for name in ('reference', 'enhanced')}
        advantage = (av['enhanced_vs_reference']['match_gain_ci95'][0] > 0
                     and all(c['enhanced']['mse'] <= c['reference']['mse']
                             for c in channels.values()))
        return dict(records=len(rows), **channels, av=av, forecast_pass=passes,
                    math_advantage=advantage)
