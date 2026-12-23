"""026 simulator. Randomized recall tests after eight successive motor families."""
from operator import index

import numpy as np

from cumulative_scene import _waves, motion, record, response, shutter
import glide_scene as env
import glide_vision as vision


FAMILIES = tuple('ABCDEFGH')
KINDS = ('return', 'changed', 'active', 'novel')
_CENTERS = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
                     [1, 1, 1, 0], [1, 1, -1, 0], [1, -1, 1, 0],
                     [1, -1, -1, 0], [1, 1, 0, 0], [0, 0, 0, 1]], float)
_FINE = _waves(np.linspace(0., 1., 513))


def _order(base):
    """Randomize a Williams design per eight blocks at the study's stride of 100."""
    group, row = divmod(base//100, 8)
    rng = env.stream(group, 6000)
    labels = rng.permutation(8)
    offset = rng.permutation(8)[row]
    return labels[(offset + np.array([0, 1, -1, 2, -2, 3, -3, 4])) % 8]


def _unit(x):
    return x/np.linalg.norm(x, axis=1, keepdims=True)


def _shapes(base):
    """Axes, cube and face diagonals in three modes. X uses the fourth."""
    basis = _CENTERS.copy()
    basis[:, :3] += env.stream(base, 6001).uniform(-.014, .014, (9, 3))
    basis[:8] = basis[_order(base)]
    return _unit(basis)


def _shift(x, base):
    """Each near-match gets a fresh random direction orthogonal to its source."""
    rng = env.stream(base, 6002)
    v = rng.normal(size=x.shape)
    v -= (x*v).sum(axis=1, keepdims=True)*x
    angle = rng.uniform(.12, .32, (len(x), 1))
    return np.cos(angle)*x + np.sin(angle)*_unit(v)


def worlds(base, n, panel=False):
    """The evaluator keeps family identities, regimes, gains and true motion."""
    n = index(n)
    if n < 16 or n % 16:
        raise ValueError('Expected a positive multiple of 16 worlds')
    if panel:
        # All four old families occur equally often in each of the first
        # two conditions. Every panel world gets an independent camera.
        slot = env.stream(base, 6003).permutation(n) % 16
        kind = np.asarray(KINDS)[slot//4]
        phase = np.where(slot < 8, slot % 4, np.minimum(slot - 4, 8))
    else:
        kind = np.full(n, 'train')
        phase = np.repeat(np.arange(8), n//8)
    family = np.asarray(FAMILIES + ('X',))[phase]
    directions = _shapes(base)[phase]
    if panel:
        changed = kind == 'changed'
        directions[changed] = _shift(directions[changed], base)
    # Scale after rotating so peak amplitude does not signal a regime change.
    gains = env.stream(base, 6005 if panel else 6004).uniform(.31, .49, n)
    peak = abs(directions @ _FINE.T).max(axis=1)
    coefficients = directions*(gains/peak)[:, None]
    return dict(kind=kind, family=family, gains=gains, coefficients=coefficients,
                bg=vision.scene(base+(60000 if panel else 50000), n))
