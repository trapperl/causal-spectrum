"""013. Register the camera and estimate a changing light from unlabeled pixels.

Frame geometry follows 012. Pose (k, dx, dy) means k counterclockwise
quarter turns (np.rot90), then a periodic shift right by dx and down by dy.
Only render sees the simulator settings. Each observation stands alone.
"""
import numpy as np

import glide_vision as vision

SIDE = vision.SIDE
_Y, _X = np.indices((SIDE, SIDE))
_INDEX = _Y * SIDE + _X
_ROT = np.stack([np.rot90(_INDEX, k) for k in range(4)])
_OFF = np.arange(-3., 4.)
_R2 = _OFF[:, None]**2 + _OFF**2
_MATCH = np.exp(-.5 * _R2 / .85**2)
_MATCH /= np.linalg.norm(_MATCH)


def _pose(pose, n):
    p = np.asarray(pose)
    if p.shape != (n, 3) or p.dtype.kind not in 'iu':
        raise ValueError('Expected (worlds,3) integer quarter turns and shifts')
    return p.astype(np.int64) % [4, SIDE, SIDE]


def _gather(frames, indices):
    return np.take_along_axis(frames.reshape(*frames.shape[:2], -1),
                              indices.reshape(*indices.shape[:2], -1), axis=2).reshape(frames.shape)


def render(bg, xy, rng, pose, style):
    """Simulator. Render one fixed pose and (gain, width) per world."""
    xy = np.asarray(xy, np.float64)
    bg = np.asarray(bg, np.float32)
    style = np.asarray(style, np.float64)
    if (xy.ndim != 3 or not xy.size or xy.shape[-1] != 2
            or bg.shape != (len(xy), SIDE, SIDE) or style.shape != (len(xy), 2)
            or not all(np.isfinite(a).all() for a in (xy, bg, style))
            or (style[:, 0] < 0).any() or (style[:, 0] > 1).any() or (style[:, 1] <= 0).any()):
        raise ValueError('Expected (n,t,2) positions, (n,32,32) backgrounds and (n,2) styles')
    k, dx, dy = _pose(pose, len(xy)).T[:, :, None, None]
    frames = rng.standard_normal((*xy.shape[:2], SIDE, SIDE), dtype=np.float32)
    frames *= .007
    frames += bg[:, None]
    p = vision._profile(xy, style[:, 1, None, None, None])
    p[:, :, 0] *= (.44 * style[:, 0].astype(np.float32))[:, None, None]
    frames += p[:, :, 1, :, None] * p[:, :, 0, None, :]
    np.clip(frames, 0., 1., out=frames)
    if not (k.any() or dx.any() or dy.any()):
        return frames
    source = _ROT[k, (_Y - dy) % SIDE, (_X - dx) % SIDE]
    return _gather(frames, source[:, None])


def _register(background, frames):
    """Optimize periodic squared error by FFT over 4 x 32 x 32 rigid poses."""
    rotated = np.stack([np.rot90(background, k, axes=(-2, -1)) for k in range(4)], axis=1)
    reference = np.fft.rfft2(rotated - rotated.mean(axis=(-2, -1), keepdims=True))
    query = np.fft.rfft2(frames)
    scores = np.fft.irfft2(query[:, :, None] * reference[:, None].conj())
    winner = scores.reshape(*frames.shape[:2], -1).argmax(axis=-1)
    k, index = np.divmod(winner, SIDE * SIDE)
    dy, dx = np.divmod(index, SIDE)
    return np.stack([k, dx, dy], axis=-1)


def _align(frames, poses):
    if not poses.any():
        return frames
    k, dx, dy = np.moveaxis(poses, -1, 0)
    y, x = np.divmod(_ROT[-k], SIDE)
    source = ((y + dy[..., None, None]) % SIDE) * SIDE + (x + dx[..., None, None]) % SIDE
    return _gather(frames, source)


def _fit(patch):
    """Fit a planar Gaussian to each wrapped patch by damped Gauss-Newton.

    Fit the peak location, log amplitude and log width together. Clipping
    limits the effect of fitting empty or poorly registered patches.
    """
    z = patch.reshape(-1, 49).astype(float)
    amplitude = np.maximum(z.max(axis=1), .001)
    width = np.full(len(z), 1.15)
    x = np.zeros_like(width)
    y = np.zeros_like(width)
    for _ in range(4):
        u = (_OFF[None, None, :] - x[:, None, None]) / width[:, None, None]
        v = (_OFF[None, :, None] - y[:, None, None]) / width[:, None, None]
        r2 = u*u + v*v
        pred = amplitude[:, None, None] * np.exp(-.5*r2)
        grad = np.stack((pred*u, pred*v, pred, pred*r2), axis=1).reshape(-1, 4, 49)
        gram = grad @ grad.swapaxes(1, 2) + 1e-5 * np.eye(4)
        residual = z - pred.reshape(-1, 49)
        step = np.linalg.solve(gram, grad @ residual[..., None])[:, :, 0]
        x = np.clip(x + width * step[:, 0], -2., 2.)
        y = np.clip(y + width * step[:, 1], -2., 2.)
        amplitude = np.clip(amplitude * np.exp(step[:, 2].clip(-.6, .6)), .001, 1.)
        width = np.clip(width * np.exp(step[:, 3].clip(-.5, .5)), .5, 2.5)
    return np.stack([x, y, amplitude, width], axis=1).reshape(*patch.shape[:2], 4)


def _measure(detector, aligned, appearance=None):
    """Estimate gain relative to discovery and width in original pixel units."""
    peak, patch = vision._peaks(aligned - detector['background'][:, None])
    fit = _fit(patch)
    amplitude, width = fit[..., 2], fit[..., 3]
    shape = detector['template']
    sigma = np.sqrt((shape * _R2).sum((1, 2)) / (2 * shape.sum((1, 2)).clip(1e-9))).clip(.5)
    # 012 stores 15% of the discovery match score as threshold. Divide the
    # recovered score by the approximate L2 norm of a unit-height Gaussian.
    reference = detector['threshold'] / (.15 * np.sqrt(np.pi) * sigma)
    gain = amplitude / np.maximum(reference[:, None], 1e-9)
    noise = detector['noise'][:, None]
    # A predeclared narrow template prevents a flexible Gaussian fit from
    # hallucinating an object at the highest noise sample on a blank frame.
    seen = (patch * _MATCH).sum(axis=(-2, -1)) > 6.5 * noise
    if appearance is None:
        ratio = width / sigma[:, None]
        appearance = seen & ((gain < .73) | (gain > 1.37) | (ratio < .8) | (ratio > 1.25))
    xy = (peak + fit[..., :2]) % SIDE
    if not appearance.all():
        # The 012 decoder, reusing its peak and patch in mixed batches.
        score = (patch * shape[:, None]).sum(axis=(-2, -1))
        fixed_seen = score > detector['threshold'][:, None]
        fixed_xy = vision._center(peak, np.maximum(patch - 2*noise[..., None, None], 0.))
        xy = np.where(appearance[..., None], xy, fixed_xy)
        seen = np.where(appearance, seen, fixed_seen)
    xy[~seen] = 0.
    style = np.stack([gain, width], axis=-1)
    style[~seen] = 0.
    return dict(xy=xy, seen=seen, appearance=appearance, style=style)


def analyze(detector, frames):
    """Read a batch (n,t,32,32) independently. Coordinates use the discovery view."""
    frames = vision._pixels(frames)
    if len(detector['background']) != len(frames):
        raise ValueError('Expected one detector per world')
    poses = _register(detector['background'], frames)
    return dict(pose=poses, **_measure(detector, _align(frames, poses)))


def decode(detector, frames, pose, appearance):
    """Localize with fixed per-world pose and optional appearance adaptation.

    With identity poses and all adaptation flags off this is exactly 012.
    """
    frames = vision._pixels(frames)
    pose = _pose(pose, len(frames))
    appearance = np.asarray(appearance)
    if (appearance.shape != (len(frames),) or appearance.dtype.kind != 'b'
            or len(detector['background']) != len(frames)):
        raise ValueError('Expected one detector and boolean adaptation flag per world')
    aligned = _align(frames, pose[:, None])
    if not appearance.any():
        return vision.encode(detector, aligned)
    result = _measure(detector, aligned, appearance[:, None])
    return result['xy'], result['seen']
