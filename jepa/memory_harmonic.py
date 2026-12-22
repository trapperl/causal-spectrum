"""Angular concentration in the leading two standardized event modes."""
import numpy as np

ORDERS = np.arange(3, 17)


def harmonic_modes(modes):
    """Measure the strongest circular harmonic of two orthonormal columns.

    Rotation changes each complex mean by a phase, reflection conjugates it.
    Neither changes its magnitude. Points at the origin have no phase.
    """
    u = np.asarray(modes, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != 2 or not np.isfinite(u).all():
        raise ValueError('Expected a finite N by 2 matrix of event modes')
    z = u[:, 0] + 1j*u[:, 1]
    radii = np.abs(z)
    keep = radii > 1.e-12
    if not keep.any():
        return dict(harmonic=0., frequency=0)
    unit = z[keep] / radii[keep]
    magnitudes = np.abs(np.mean(unit[:, None] ** ORDERS, axis=0))
    peak = float(np.clip(magnitudes.max(), 0., 1.))
    # A regular polygon also maximizes all multiples of its lowest order.
    i = np.flatnonzero(magnitudes >= peak - 1.e-10)[0]
    return dict(harmonic=peak, frequency=int(ORDERS[i]))


def harmonic(x):
    """Project a single observed panel onto its first two left singular vectors."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected a finite matrix of hidden features')
    n, d = x.shape
    if n < 3 or d < 2:
        return dict(harmonic=0., frequency=0)
    c = x - x.mean(axis=0)
    gram = c @ c.T if n <= d else c.T @ c
    values, modes = np.linalg.eigh(gram)
    if values[-1] <= 0. or values[-2] <= values[-1] * 1.e-12:
        return dict(harmonic=0., frequency=0)
    modes = modes[:, -2:]
    if n > d:
        modes = (c @ modes) / np.sqrt(values[-2:])
    return harmonic_modes(modes)
