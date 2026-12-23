"""Demonstration-free collocation and feedback with a learned acceleration map."""
import numpy as np


T = 160
HOLD = 100
DT = .02
TORQUES = np.linspace(-5., 5., 41)
DOWN = np.array([np.pi, 0., 0., 0.])
ENDPOINTS = np.array([DOWN[:2], DOWN[:2], [0., 0.], [0., 0.]])


def solve_blocks(diag, upper, rhs):
    """Parallel elimination of odd blocks in a symmetric positive definite band."""
    if len(diag) <= 4:
        return np.linalg.solve(diag[0] if len(diag) == 1 else dense(diag, upper),
                               rhs.reshape(-1, 1)).reshape(rhs.shape)
    n = len(diag)
    count = n//2
    left = upper[::2]
    right = np.zeros_like(left)
    right[:len(upper[1::2])] = upper[1::2]
    terms = np.concatenate((left.transpose(0, 2, 1), right, rhs[1::2]), axis=-1)
    t = np.linalg.solve(diag[1::2], terms)
    a, b, c = t[:, :, :4], t[:, :, 4:8], t[:, :, 8:]
    D = diag[::2].copy()
    r = rhs[::2].copy()
    D[:count] -= left@a
    r[:count] -= left@c
    k = len(D)-1
    D[1:] -= right[:k].transpose(0, 2, 1)@b[:k]
    r[1:] -= right[:k].transpose(0, 2, 1)@c[:k]
    x = np.empty_like(rhs)
    x[::2] = solve_blocks(D, -left[:k]@b[:k], r)
    x[1::2] = c-a@x[::2][:count]
    x[1::2][:k] -= b[:k]@x[2::2]
    return x


def dense(d, u):
    a = np.zeros((len(d), 4, len(d), 4))
    i = np.arange(len(d))
    a[i, :, i, :] = d
    a[i[:-1], :, i[1:], :] = u
    a[i[1:], :, i[:-1], :] = u.transpose(0, 2, 1)
    return a.reshape(4*len(d), -1)


def angles(x):
    return np.vstack([ENDPOINTS[:2], x, ENDPOINTS[2:]])


def fields(x):
    """Convert free angle nodes to the current state and desired acceleration."""
    full = angles(x)
    velocity = np.diff(full, axis=0)/DT
    return np.column_stack((full[1:-1], velocity[:-1], np.diff(velocity, axis=0)/DT))


def inverse(accel, v):
    """Project the desired acceleration onto the one-dimensional command line."""
    z = np.empty((*v.shape[:-1], 2, 5), dtype=v.dtype)
    z[..., :, :4] = v[..., None, :4]
    z[..., :, 4] = [-3., 3.]
    pair = accel(z)
    b = (pair[..., 1, :]-pair[..., 0, :])/6
    offset = v[..., 4:] - pair.mean(-2)
    norm = (b*b).sum(-1)
    norm = np.where(norm.real > 1.e-10, norm, 1.e-10)
    u = (b*offset).sum(-1)/norm
    miss = (b[..., 0]*offset[..., 1]-b[..., 1]*offset[..., 0])/np.sqrt(norm)
    return np.stack((u, miss), axis=-1)


def residual(accel, v, limit):
    values = inverse(accel, v)
    u, miss = values[..., 0], values[..., 1]
    return np.stack([.025*u, .01*v[..., 2], .01*(v[..., 2]+v[..., 3]),
                     np.logaddexp(0.,(abs(u)-limit)*18)/18, .32*miss], axis=-1)


# Three consecutive two-angle nodes define one transition. Each row gives the
# change in (q,r,v,w,dv,dw) due to a unit perturbation of one angle at one node.
SHIFT = np.kron(np.array([[0., 1., 0.],[-1./DT, 1./DT, 0.],
                           [1./DT**2, -2./DT**2, 1./DT**2]]), np.eye(2)).T


def hessian(accel, x, limit, scale):
    """Assemble adjacent two-tick Gauss–Newton blocks with complex-step derivatives."""
    v = fields(x)
    y = residual(accel, v, limit)
    z = inverse(accel, v+SHIFT[:, None]*1.e-18j)
    du, dm = (z.imag*1.e18).transpose(2, 1, 0)
    u = z[0, :, 0].real
    deriv = np.empty((T, 5, 6))
    deriv[:, 0] = .025*du
    deriv[:, 1] = .01*SHIFT[:, 2]
    deriv[:, 2] = .01*(SHIFT[:, 2]+SHIFT[:, 3])
    deriv[:, 3] = (np.sign(u)/(1+np.exp(18*(limit-abs(u)))))[:, None]*du
    deriv[:, 4] = .32*dm
    mask = np.array([1/scale]*3+[1., 1.])
    # Pairing adjacent ticks turns the five-diagonal system into three block
    # diagonals. The outer angle pairs are fixed, so omit their rows and columns.
    a = np.zeros((T//2, 10, 8))
    a[:, :5, :6] = deriv[::2]*mask[:, None]
    a[:, 5:, 2:] = deriv[1::2]*mask[:, None]
    rhs = (y*mask).reshape(T//2, 10, 1)
    moment = a.transpose(0, 2, 1)@a
    g = a.transpose(0, 2, 1)@rhs
    return (moment[:-1, 4:, 4:]+moment[1:, :4, :4], moment[1:-1, :4, 4:],
            g[:-1, 4:]+g[1:, :4], np.sum(rhs**2), mask)


def minimize(accel, x, guard):
    """Gradually favor dynamic consistency over speed and effort regularizers."""
    damp = 1.
    for scale, steps in [(1., 65), (6., 34), (100., 20), (1000., 8)]:
        for i in range(steps):
            if i % 10 == 0:
                guard()
            D, E, g, err, mask = hessian(accel, x, 4.6, scale)
            for _ in range(6):
                d = solve_blocks(D+damp*np.eye(4), E, g).reshape(-1, 2)
                r = residual(accel, fields(x-d), 4.6)*mask
                if np.sum(r**2) < err:
                    x = x-d
                    damp = max(1.e-5, damp*.4)
                    break
                damp *= 6
            if np.max(abs(d)) < 1.e-7:
                break
        damp = min(damp, 1.)
    return x


def start(amp):
    """A single harmonic around the start and a smooth interpolation to the goal."""
    t = np.arange(1, T-1)/T
    a = np.minimum(1., 4*(1-t))
    envelope = a*a*(3-2*a)
    wave = amp*np.sin(t*2*np.pi)*np.minimum(1., 3*t)
    return np.column_stack((envelope*(np.pi+wave), np.zeros(len(t))))


def error(z, reference=0.):
    out = np.asarray(z, float)-reference
    out[..., :2] = (out[..., :2]+np.pi)%(2*np.pi)-np.pi
    return out


def transition(accel, z):
    speed = z[..., 2:4]+DT*accel(z)
    return np.concatenate((z[..., :2]+DT*speed, speed), axis=-1)


def feedback(accel, path, u):
    """Affine time-varying LQR. Keep the modeled transition defect as a drift."""
    z = np.column_stack([path, np.r_[u, 0.]])
    mid = transition(accel, z)
    a = transition(accel, z[:, None]+1.e-18j*np.eye(5))
    a = (a.imag*1.e18).transpose(0, 2, 1)
    c = mid-np.vstack([path[1:], path[-1]])
    active = np.diag([12., 8., .25, .2])
    hold = np.diag([60., 35., .8, .6])
    gain = np.empty((T+1, 4))
    bias = np.empty(T+1)
    p = hold.copy()
    h = np.zeros(4)
    for j in range(T+140, -1, -1):
        k = min(T, j)
        A, b = a[k, :, :4], a[k, :, 4]
        r = .03 if k == T else .04
        pb = p@b
        den = r+b@pb
        g = A.T@pb
        delta = p@c[k]+h
        gain[k] = -g/den
        bias[k] = z[k, 4]-b@delta/den
        h = A.T@delta-g*(b@delta/den)
        p = (hold if k == T else active)+A.T@p@A-np.outer(g, g)/den
        p = .5*(p+p.T)
    return gain, bias


def plan(accel, seed, guard=lambda: None):
    """Plan one body from a vectorized analytic map affine in the last input."""
    amp = np.random.default_rng(seed).uniform(.9, 1.1)
    x = minimize(accel, start(amp), guard)
    v = fields(x)
    path = np.vstack([v[:, :4], np.zeros(4)])
    u = np.clip(inverse(accel, v)[:, 0], -5., 5.)
    pred = transition(accel, np.column_stack((path[:-1], u)))
    defect = float(abs(pred-path[1:]).max())
    gain, bias = feedback(accel, path, u)
    if not (np.isfinite(defect) and np.isfinite(gain).all() and np.isfinite(bias).all()):
        raise ValueError('Non-finite plan')
    return dict(path=path, torque=u, gain=gain, bias=bias, residual=defect, feasible=defect < .005)


def stack(plans):
    return {name: np.stack([p[name] for p in plans]) for name in plans[0]}


def choose(stacked, sensed, j, rank):
    """Rank the 41 legal commands by distance from the feedback request."""
    k = min(T, j)
    delta = error(sensed, stacked['path'][:, k])
    target = (stacked['gain'][:, k]*delta).sum(1)+stacked['bias'][:, k]
    grid = np.broadcast_to(TORQUES[None, :, None], (len(target), len(TORQUES), 1))
    return TORQUES[rank(grid, np.clip(target, -5., 5.)[:, None]).argmin(1)]
