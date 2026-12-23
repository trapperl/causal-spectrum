"""024 evaluator. Only the camera frames and commanded pulses leave the lab."""
import numpy as np

import glide_scene as env
import glide_vision as vision


KINDS = ('single', 'mix', 'alien', 'linear')


def worlds(base, n, source=False):
    """Two unknown nonlinearities per block. Sources only see them separately."""
    if n < 8 or n % 8:
        raise ValueError('Balanced blocks need multiples of eight')
    shape = env.stream(base, 4000)
    k = shape.uniform(2.2, 5.5)
    f = shape.uniform(1.65, 2.15)*np.pi
    q = shape.uniform(3.3, 4.2)*np.pi
    rng = env.stream(base, 4001 if source else 4002)
    slot = rng.permutation(n) % 8
    if source:
        kind = np.zeros(n, int)
        first = slot < 4
    else:
        # Four singletons, two mixtures, one unseen family and one linear.
        kind = np.array([0, 0, 0, 0, 1, 1, 2, 3])[slot]
        first = slot < 2
    gains = rng.uniform(.68, 1.16, (n, 3))
    gains[:, 0] *= first | (kind == 1)
    gains[:, 1] *= (~first & (kind == 0)) | (kind == 1)
    gains[:, 2] *= kind == 2
    gains[kind == 1] *= .76
    return dict(kind=kind, gains=gains, k=k, f=f, q=q,
                bg=vision.scene(base+(10000 if source else 20000), n))


def response(w, z):
    """Continuous per-press velocity. The learner never sees the shape or family."""
    k, f, q = w['k'], w['f'], w['q']
    extra = np.stack((np.tanh(k*z)/np.tanh(k)-z,
                      .34*(np.sin(f*z)-z*np.sin(f)),
                      .30*(np.sin(q*z)-z*np.sin(q))), axis=-1)
    return z + np.einsum('n...j,nj->n...', extra, w['gains'])


def motion(w, actions):
    """Independently integrate the actuator from rest and the glider's path."""
    u = np.array([-1., -.5, 0., .5, 1.])[actions]
    z = np.zeros_like(u)
    previous = 0.
    for j in range(4):
        previous = (previous+u[..., j])/2
        z[..., j] = previous
    return np.cumsum(response(w, z), axis=-1)


def shutter(w, base, part):
    """Four blank exposures with independent camera noise."""
    return vision.render(w['bg'], np.zeros((len(w['bg']), 4, 2)),
                         env.stream(base, part), gain=0.)


def record(w, actions, base, part):
    """Each intervention is resettable. Noise and initial position are paired."""
    x = motion(w, actions)
    rng = env.stream(base, part)
    xy = rng.uniform(0, 32., (len(x), 1, 2))+np.zeros((len(x), 5, 2))
    xy[:, 1:, 0] += x
    return vision.render(w['bg'], xy % 32., rng)
