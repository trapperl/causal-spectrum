"""Independent hidden physics and camera for 021–023. Used by the evaluator only."""
import numpy as np

import glide_scene as env
import glide_vision as vision


KINDS = ('none', 'saturating', 'wave', 'thrust', 'inertia', 'joint', 'mixed', 'double')


def world(base, n, *, related=None):
    """A related task shares only the added force's structure, never coefficients."""
    if n < 8 or n % 8:
        raise ValueError('Need equal numbers of all eight cases')
    rng = env.stream(base, 2000)
    old, _, _ = env.machines(base, n)
    if related is None:
        kind = rng.permutation(n) % 8
        code = np.zeros((n, 2, 5), int)
        for i, group in enumerate(kind):
            # Each new term uses a random spatial direction and optional gates.
            used = set()
            for j in range(0 if group == 0 else 2 if group >= 6 else 1):
                while True:
                    m, k = rng.integers(-5, 6, 2)
                    if m < 0 or (m == 0 and k < 0):
                        m, k = -m, -k
                    if 2 <= abs(m)+abs(k) <= 5 and (m, k) not in used:
                        break
                used.add((m, k))
                mode = (2, 3)[j] if group == 6 else (4, 5)[j] if group == 7 else group
                speed = rng.integers(1, 3) if mode in (4, 5) else 0
                control = rng.integers(1, 3) if mode in (3, 5) else 0
                code[i, j] = (m, k, rng.integers(2), speed, control)
    else:
        code, kind = related['code'].copy(), related['kind'].copy()
        if len(code) != n:
            raise ValueError('Task counts differ')
    phase = rng.uniform(-np.pi, np.pi, (n, 2))
    gain = np.where(code[:, :, 3] > 0, rng.uniform(.18, .34, (n, 2)),
                    rng.uniform(.32, .62, (n, 2)))
    gain[(code[:, :, :2] == 0).all(2)] = 0.
    coeff = np.stack([gain*np.cos(phase), gain*np.sin(phase)], -1)
    return dict(base=base, bg=vision.scene(base, n), old=old, code=code, kind=kind, coeff=coeff)


def step(w, p, v, a):
    """Batched displacement calculation, implemented independently of the learner."""
    n = len(w['bg'])
    if p.shape != v.shape or p.shape[0] != n or p.shape[:-1] != a.shape:
        raise ValueError('Expected aligned states and actions')
    old = w['old']
    pos = np.moveaxis(p.reshape(n, -1, 2), -1, 0)
    x, y = pos*(np.pi/16)
    speed = v.reshape(n, -1, 2)
    push = env.PUSH[a].reshape(n, -1, 2)
    fields = np.stack((np.sin(x), np.cos(x), np.sin(y), np.cos(y)), axis=-1)
    vel = (old['drift'][:, None]+speed @ old['inertia']+push @ old['motor']
           + fields @ old['current'])
    for j in range(2):
        m, k, c, speed_axis, button = w['code'][:, j].T[:, :, None]
        angle = m*x + k*y
        effect = np.where(c, np.cos(angle), np.sin(angle))
        saturating = w['kind'] == 1
        effect[saturating] = np.tanh(4*effect[saturating])
        effect *= np.where(speed_axis == 0, 1., np.where(speed_axis == 1, speed[..., 0], speed[..., 1]))
        effect *= np.where(button == 0, 1., np.where(button == 1, push[..., 0], push[..., 1]))
        vel += w['coeff'][:, j, None, :] * effect[..., None]
    vel = vel.reshape(p.shape).clip(-6., 6.)
    return (p+vel) % 32, vel


def discovery(w, length):
    base, n = w['base'], len(w['bg'])
    state = env.start(base, n, 2001)
    a = env.stream(base, 2002).integers(0, 5, (n, length))
    path = [state[0]]
    for u in a.T:
        state = step(w, *state, u)
        path.append(state[0])
    return vision.render(w['bg'], np.stack(path, axis=1), env.stream(base, 2003)), a
