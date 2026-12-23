"""025 evaluator. A long sequence and a fixed, separately rendered transfer panel."""
from itertools import combinations

import numpy as np

import glide_scene as env
import glide_vision as vision
from scientist_scene import shutter


PHASES = ('A', 'B', 'C', 'D', 'D2', 'E', 'F', 'A')
FAMILIES = ('A', 'B', 'C', 'D', 'D2', 'E', 'F', 'G')
PANEL = (tuple(c for c in 'ABCD' for _ in range(4))
         + tuple(a+b for a, b in combinations('ABCD', 2) for _ in range(2))
         + ('G',)*4)
FREQ = np.pi*np.arange(1, 5)
# Balance presentation order and immediate predecessors in each four blocks.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def _waves(z):
    # Enforce the full-push anchor exactly, even with roundoff in sin(k*pi).
    z = np.asarray(z)[..., None]
    return np.sin(FREQ*z)-z*np.sin(FREQ)


def _shapes(base):
    """Smooth, odd, block-specific shapes. Rotate D slightly in the fifth era."""
    rng = env.stream(base, 5000)
    basis = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
                      [1, 1, 1, 0], [1, 1, -1, 0], [1, -1, 1, 0],
                      [0, 0, 0, 1]], float)
    basis += rng.uniform(-.045, .045, size=basis.shape)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    basis[:4] = basis[list(ORDERS[(base//100) % 4])]
    d = basis[3]
    v = np.array([1., -1., 0., 0.])
    v -= (v @ d)*d
    angle = rng.uniform(.22, .29)
    shifted = np.cos(angle)*d + np.sin(angle)*v/np.linalg.norm(v)
    shapes = np.insert(basis, 4, shifted, axis=0)
    # Set the gain scale using a fine grid independent of the planning grid.
    peak = abs(shapes @ _waves(np.linspace(0., 1., 513)).T).max(axis=1)
    return shapes/peak[:, None]


def worlds(base, n, panel=False):
    """Only the evaluator gets the phase, labels and response coefficients."""
    if panel:
        if n != len(PANEL):
            raise ValueError('Expected 32 independent diagnostic worlds')
        kind = np.array(PANEL)
        phase = np.full(n, -1, int)
    else:
        if n < 16 or n % len(PHASES):
            raise ValueError('Expected eight equal phases with at least two worlds each')
        phase = np.repeat(np.arange(len(PHASES)), n//len(PHASES))
        kind = np.asarray(PHASES)[phase]
    shapes = dict(zip(FAMILIES, _shapes(base)))
    rng = env.stream(base, 5002 if panel else 5001)
    gains = rng.uniform(.31, .49, (n, 2))
    coefficients = np.zeros((n, 4))
    for i, name in enumerate(kind):
        if name in shapes:
            gains[i, 1] = 0.
            coefficients[i] = gains[i, 0]*shapes[name]
        else:
            gains[i] *= .7
            coefficients[i] = gains[i, 0]*shapes[name[0]]+gains[i, 1]*shapes[name[1]]
    return dict(kind=kind, phase=phase, gains=gains, coefficients=coefficients,
                bg=vision.scene(base+(40000 if panel else 30000), n))


def response(w, z):
    """Evaluate h(z) for one or many signals per world."""
    return z + np.einsum('n...j,nj->n...', _waves(z), w['coefficients'])


def motion(w, actions):
    """Reset at rest for each sequence, then integrate its commands."""
    u = np.asarray(actions)
    if (u.ndim < 2 or u.shape[0] != len(w['kind']) or not u.size
            or u.dtype.kind not in 'iu' or u.min() < 0 or u.max() > 4):
        raise ValueError('Expected a batch of command sequences with indices 0..4')
    push = np.array([-1., -.5, 0., .5, 1.])[u]
    z = np.empty_like(push)
    previous = 0.
    for j in range(push.shape[-1]):
        previous = z[..., j] = (previous+push[..., j])/2
    return np.cumsum(response(w, z), axis=-1)


def record(w, actions, base, part):
    """Return one unlabelled movie per world, including the initial exposure."""
    x = motion(w, actions)
    if x.ndim != 2:
        raise ValueError('Expected one trajectory per camera')
    rng = env.stream(base, part)
    xy = np.repeat(rng.uniform(0., 32., (len(x), 1, 2)), x.shape[1]+1, axis=1)
    xy[:, 1:, 0] += x
    return vision.render(w['bg'], xy % 32., rng)
