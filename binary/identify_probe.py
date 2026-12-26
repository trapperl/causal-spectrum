"""Choose a short motor test using only local maps estimated by the controller."""
from itertools import product

import numpy as np

from gravity_model import grid


PERIOD = 12
WINDOW = 9


def candidates():
    """Each block spends the same squared tap budget as a 1.5 N m impulse."""
    rows = [np.eye(1, PERIOD)[0]*1.5]
    for amps, spacings in (((1., .5, 1.), range(1, 6)), ((.75,)*4, range(1, 4))):
        for gap in spacings:
            for signs in product((-1, 1), repeat=len(amps)-1):
                row = np.zeros(PERIOD)
                row[gap*np.arange(len(amps))] = np.array(amps)*(1, *signs)
                rows.append(row)
    return np.array(rows)


def scores(matrices, gains, taps):
    """Predicted separation for each active hypothesis and candidate block.

    The local controller for each hypothesis simulates its own plant from
    upright. Score all 12 possible alignments of a recent sensor window.
    """
    state = np.zeros((len(gains), len(taps), 5))
    series = []
    for t in range(4*PERIOD):
        u = (state[..., :4]*gains[:, None, :]).sum(-1)
        u += (-1)**(t//PERIOD)*taps[:, t % PERIOD]
        state[..., 4] = grid(u)
        if t >= 3*PERIOD-WINDOW+1:
            series.append(state.copy())
        state[..., :4] = state@matrices.swapaxes(1, 2)
    path = np.stack(series, axis=2)
    # Predict the visible increment each law would add to the normal
    # forecast on the SAME states and applied torques.
    effects = (matrices[1:, :2]-matrices[0, :2]).cumsum(axis=1)
    delta = (path@effects.reshape(-1, 5).T).reshape((*path.shape[:-1], -1, 2))
    windows = np.lib.stride_tricks.sliding_window_view(delta, WINDOW, axis=2)
    d = np.diff(np.eye(WINDOW+2), n=2, axis=0)
    precision = np.linalg.inv(d@d.T+.003*np.eye(WINDOW))
    vectors = (windows@np.linalg.cholesky(precision)).reshape(
        len(gains), len(taps), PERIOD, len(effects), -1)
    gram = vectors@vectors.swapaxes(-1, -2)
    strength = gram.diagonal(axis1=-2, axis2=-1)
    # Subtract the best rescaled rival. Parallel effects are ambiguous even
    # when their absolute magnitudes are large.
    residual = strength[..., :, None]-gram**2/np.maximum(strength[..., None, :], 1.e-20)
    i = np.arange(len(effects))
    residual[..., i, i] = strength
    worst = np.maximum(residual.min(axis=-1), 0.)
    # Normal must distinguish any change. Under a specific hypothesis test
    # its separation from its nearest rival.
    specific = worst[1+i, :, :, i]
    separation = np.concatenate([worst[:1].min(axis=-1), specific])
    peak = abs(path[..., :2].cumsum(axis=-1)).max(axis=(-1, -2))
    return np.log1p(separation/.00045**2).mean(axis=-1)/(1+(peak/.04)**4)


def plan(matrices, gains):
    """Return one signed 12-tick template per hypothesis. The caller alternates polarity."""
    matrices, gains = np.asarray(matrices, float), np.asarray(gains, float)
    if matrices.shape != (5, 4, 5) or gains.shape != (5, 4):
        raise ValueError('Expected five state maps and matching feedback rows')
    if not np.isfinite(matrices).all() or not np.isfinite(gains).all():
        raise ValueError('Nonfinite local model')
    taps = candidates()
    return taps[scores(matrices, gains, taps).argmax(axis=1)]
