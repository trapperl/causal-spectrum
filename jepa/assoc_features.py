"""Content keys in a frozen encoder's feature coordinates, with no row matching."""
import numpy as np

ORDERS = np.arange(3, 17)


def sketch(x):
    """Return the leading feature plane, unwhitened angular moments and mean.

    A panel with fewer than two resolved axes gets a zero key. Events
    projected onto the origin have no direction and do not enter the moments.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite matrix of feature changes')
    n, d = x.shape
    center = x.mean(axis=0)
    c = x - center
    empty = (np.zeros((d, 2)), np.zeros(len(ORDERS), dtype=np.complex128), center)
    if n < 3 or d < 2:
        return empty
    gram = c @ c.T if n < d else c.T @ c
    values, axes = np.linalg.eigh(gram)
    if values[-1] <= 0. or values[-2] <= values[-1] * 1.e-12:
        return empty
    basis = axes[:, -1:-3:-1]
    if n < d:
        # Lift the left singular vectors back into the encoder coordinates.
        basis = (c.T @ basis) / np.sqrt(values[-1:-3:-1])
        basis = np.linalg.qr(basis, mode='reduced')[0]
    z = c @ basis
    points = z[:, 0] + 1j*z[:, 1]
    radius = np.abs(points)
    keep = radius > radius.max() * 1.e-12
    if not keep.any():
        return empty
    unit = points[keep] / radius[keep]
    moments = np.mean(unit[:, None] ** ORDERS, axis=0)
    return np.ascontiguousarray(basis), moments, center


def compare(old_basis, old_moments, new_basis, new_moments):
    """Compare two planes and phase-sensitive moments after orthogonal alignment."""
    old, new = (np.asarray(b, dtype=np.float64) for b in (old_basis, new_basis))
    a, b = (np.asarray(v, dtype=np.complex128) for v in (old_moments, new_moments))
    if old.ndim != 2 or old.shape[1] != 2 or old.shape != new.shape:
        raise ValueError('Expected matching feature dimensions and two columns')
    if a.shape != ORDERS.shape or b.shape != ORDERS.shape:
        raise ValueError('Expected one moment per order from 3 through 16')
    cross = new.T @ old
    overlap = float(np.clip(np.sum(cross * cross) / 2., 0., 1.))
    u, singular, vt = np.linalg.svd(cross)
    if singular[-1] < 1.e-12:
        # A missing axis leaves the relative phase undefined.
        return overlap, np.zeros(len(ORDERS))
    q = u @ vt
    # For row coordinates z @ q, (1, 0) maps to the first row of q.
    # A reflection conjugates z before this phase is applied.
    phase = q[0, 0] + 1j*q[0, 1]
    if q[0, 0]*q[1, 1] < q[0, 1]*q[1, 0]:
        b = b.conj()
    aligned = b * phase ** ORDERS
    return overlap, (a * aligned.conj()).real
