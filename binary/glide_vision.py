"""012. A moving light on a periodic image and an unlabelled visual encoder.

Only scene and render use the simulator. Fit takes discovery pixels alone.
Coordinates are (column x, row y), measured in pixels with period 32.
"""
from operator import index as integer

import numpy as np


SIDE = 32
_AXIS = np.arange(SIDE)
_OFFSETS = np.arange(-3, 4)
_PHASE = np.exp((2j*np.pi/SIDE)*_OFFSETS)
_FORMAT = 'glide-vision-v1'


def _profile(xy, width):
    """Separable periodic bell, smooth even at the wrap point."""
    chord = np.sin((xy[..., None]-_AXIS)*(np.pi/SIDE))*(SIDE/np.pi)
    return np.exp(-0.5*(chord/width)**2).astype(np.float32)


def scene(base, n):
    """Fixed textured backgrounds with four stationary lights per world."""
    n = integer(n)
    if n <= 0:
        raise ValueError('Expected at least one world')
    rng = np.random.default_rng([12901, integer(base)])
    x, y = np.meshgrid(_AXIS, _AXIS)
    phase = rng.uniform(0., 2*np.pi, (2, n, 1, 1))
    texture = (.12 + .028*np.sin(2*np.pi*(x+2*y)/SIDE + phase[0])
               + .021*np.cos(2*np.pi*(3*x-y)/SIDE + phase[1])
               + rng.uniform(-.018, .018, (n, SIDE, SIDE)))
    centers = rng.uniform(0., SIDE, (n, 4, 2))
    p = _profile(centers, rng.uniform(.9, 1.7, (n, 4, 1, 1)))
    strength = rng.uniform(.35, .46, (n, 4, 1, 1))
    lights = strength * p[:, :, 1, :, None] * p[:, :, 0, None, :]
    return np.minimum(.53, texture + lights.max(axis=1)).astype(np.float32)


def render(background, xy, rng, gain=1.):
    """Render (world, time, 32, 32) pixels. Only the moving light changes gain.

    Pass a NumPy Generator. For paired contrast conditions, initialize the
    generator from the same seed to preserve every frame's noise realization.
    """
    bg = np.asarray(background, np.float32)
    xy = np.asarray(xy, np.float64)
    if (xy.ndim != 3 or not xy.size or xy.shape[-1] != 2
            or bg.shape != (len(xy), SIDE, SIDE)
            or not np.isfinite(xy).all() or not np.isfinite(bg).all()):
        raise ValueError('Expected finite (n,32,32) scenery and (n,t,2) coordinates')
    gain = np.broadcast_to(np.asarray(gain, np.float32), xy.shape[:2])
    if not np.isfinite(gain).all() or gain.min() < 0 or gain.max() > 1:
        raise ValueError('Expected contrast from zero to one')
    frames = rng.standard_normal((*xy.shape[:2], SIDE, SIDE), dtype=np.float32)
    frames *= .007
    frames += bg[:, None]
    p = _profile(xy, 1.12)
    p[:, :, 0] *= (.44*gain)[..., None]
    for i in range(0, len(frames), 8):
        part = p[i:i+8]
        frames[i:i+8] += part[:, :, 1, :, None] * part[:, :, 0, None, :]
    return np.clip(frames, 0., 1., out=frames)


def _pixels(frames):
    a = np.asarray(frames, np.float32)
    if a.ndim != 4 or not a.size or a.shape[-2:] != (SIDE, SIDE) or not np.isfinite(a).all():
        raise ValueError('Expected a finite nonempty (n,t,32,32) pixel array')
    return a


def _peaks(frames):
    """Gather one wrapped 7 by 7 patch about the maximum of each frame."""
    n, t = frames.shape[:2]
    at = frames.reshape(n, t, -1).argmax(axis=2)
    y, x = np.divmod(at, SIDE)
    rows = (y[..., None, None] + _OFFSETS[:, None]) % SIDE
    cols = (x[..., None, None] + _OFFSETS) % SIDE
    patch = frames[np.arange(n)[:, None, None, None], np.arange(t)[None, :, None, None],
                   rows, cols]
    return np.stack((x, y), axis=-1), patch


def _center(peaks, mass):
    """First circular moment of each axis, relative to the integer peak."""
    marginals = np.stack((mass.sum(axis=-2), mass.sum(axis=-1)), axis=-2)
    phase = np.angle((marginals*_PHASE).sum(axis=-1))
    xy = (peaks + phase*(SIDE/(2*np.pi))) % SIDE
    # Very small negative offsets can round to SIDE under floating remainder.
    return np.where(xy == SIDE, 0., xy)


def fit(frames):
    """Learn per-world background, noise, foreground shape and detection threshold.

    The light must move enough that most observations of a pixel show its
    background. Each template is a mean of aligned positive residual patches,
    normalized to unit length so its score has the units of sensor noise.
    """
    images = _pixels(frames)
    n = len(images)
    bg = np.empty((n, SIDE, SIDE), np.float32)
    template = np.empty((n, 7, 7), np.float64)
    noise, threshold = np.empty(n), np.empty(n)
    for i in range(0, n, 8):
        sl = slice(i, i+8)
        bg[sl] = np.median(images[sl], axis=1)
        residual = images[sl] - bg[sl, None]
        noise[sl] = np.median(np.abs(residual), axis=(1, 2, 3))/0.67448975
        _, patches = _peaks(residual)
        shape = np.maximum(patches.mean(axis=1, dtype=np.float64), 0.)
        norm = np.linalg.norm(shape, axis=(1, 2))
        template[sl] = shape/np.maximum(norm, 1e-12)[:, None, None]
        scores = (patches*template[sl, None]).sum(axis=(-1, -2))
        threshold[sl] = np.maximum(6*noise[sl], .15*np.median(scores, axis=1))
    return dict(background=bg, template=template, noise=noise, threshold=threshold)


def encode(model, frames):
    """Localize each frame independently. Missing estimates are (0,0), seen=False."""
    images = _pixels(frames)
    if len(model['background']) != len(images):
        raise ValueError('Model and image batches have different world counts')
    xy = np.empty((*images.shape[:2], 2), np.float64)
    seen = np.empty(images.shape[:2], bool)
    for i in range(0, len(images), 8):
        sl = slice(i, i+8)
        peaks, patches = _peaks(images[sl] - model['background'][sl, None])
        score = (patches*model['template'][sl, None]).sum(axis=(-1, -2))
        seen[sl] = score > model['threshold'][sl, None]
        mass = np.maximum(patches - 2*model['noise'][sl, None, None, None], 0.)
        xy[sl] = _center(peaks, mass)
    xy[~seen] = 0.
    return xy, seen


def raw(frames):
    """A single-frame control. Subtract the border median of the brightest patch."""
    peaks, patch = _peaks(_pixels(frames))
    edge = np.maximum(np.abs(_OFFSETS[:, None]), np.abs(_OFFSETS)) == 3
    level = np.median(patch[..., edge], axis=-1)
    return _center(peaks, np.maximum(patch - level[..., None, None], 0.))


def export(model, index=0):
    """Return one fitted world as JSON data, excluding frames and simulator state."""
    if isinstance(index, (bool, np.bool_)) or not 0 <= integer(index) < len(model['background']):
        raise ValueError('Invalid world index')
    return dict(format=_FORMAT, **{k: model[k][index].tolist()
                for k in ('background', 'template', 'noise', 'threshold')})


def load(obj):
    """Restore a JSON record as a batch of one world."""
    shapes = dict(background=(SIDE, SIDE), template=(7, 7), noise=(), threshold=())
    if (not isinstance(obj, dict) or obj.get('format') != _FORMAT
            or set(obj) != set(shapes) | {'format'}):
        raise ValueError('Unexpected vision model format')
    model = {}
    for key, shape in shapes.items():
        a = np.asarray(obj[key])
        if (a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all()
                or a.min() < 0 or (key in ('background', 'template') and a.max() > 1)):
            raise ValueError(f'Invalid vision model field {key}')
        model[key] = a.astype(np.float32 if key == 'background' else np.float64)[None]
    return model
