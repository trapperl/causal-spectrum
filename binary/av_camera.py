"""A calibrated RGB sensor for the two-link pendulum.

Only frame() needs the mechanism geometry. During calibration each example
supplies an image and the absolute angle of each link clockwise from upright.
At decision time the encoder sees only pixels and the fitted coefficients.
"""
import numpy as np


SIZE = 64
SAMPLES = 512
_THRESHOLD = 16
_PIXELS = SIZE*SIZE
_DY, _DX = (axis.ravel() for axis in np.mgrid[-3:4, -3:4])
_PIVOT = np.zeros(_PIXELS, dtype=np.uint8)
_RADIUS = np.hypot(_DX-.5, _DY-.5)
_PIVOT[(31+_DY)*SIZE+31+_DX] = np.rint(182*np.clip(2.55-_RADIUS, 0, 1))


def _render(a, out):
    n = len(a)
    offsets = (_PIXELS*np.arange(n))[:, None]
    # Both rods are sampled twice per pixel. Distribute each sample between
    # the four enclosing pixels, and keep the brightest one at overlaps.
    shade = np.tile(_PIVOT, n)
    x = y = 31.5
    markers = []
    for angle, length in zip(a.swapaxes(0, 1), (16, 12), strict=True):
        end_x, end_y = x+length*np.sin(angle), y-length*np.cos(angle)
        t = np.arange(2*length)/(2*length)
        sx, sy = x+(end_x-x)*t, y+(end_y-y)*t
        ix, iy = sx.astype(int), sy.astype(int)
        dx, dy = sx-ix, sy-iy
        ids = offsets+SIZE*iy+ix
        for k, weight in ((0, (1-dx)*(1-dy)), (1, dx*(1-dy)),
                          (SIZE, (1-dx)*dy), (SIZE+1, dx*dy)):
            np.maximum.at(shade, ids+k, (173*weight+.5).astype('u1'))
        x, y = end_x, end_y
        markers.append((x, y))
    rgb = out.reshape(-1, 3)
    rgb[:, 0] = rgb[:, 1] = shade+16
    rgb[:, 2] = shade+29
    # A red elbow and mint tip have opposite chromatic contrasts. The two
    # sites are always twelve pixels apart. The tip may cover the pivot.
    for j, (x, y) in enumerate(markers):
        col = (x+.5).astype(int)+_DX
        row = (y+.5).astype(int)+_DY
        radius2 = (x-col)**2+(y-row)**2
        w = (200*np.maximum(0, 1-radius2/3.2**2)**3+.5).astype('u1')
        active = w > 0
        ids, w = (offsets+row*SIZE+col)[active], w[active]
        rgb[ids, j] = 38+_THRESHOLD+w
        rgb[ids, 1-j] = 38
        rgb[ids, 2] = 31 if j == 0 else 38+w-w//4


def frame(angles):
    """Render (..., 2) absolute tilts to (..., 64, 64, 3) RGB bytes.

    The caller controls angle jitter. Rasterization itself is deterministic.
    """
    a = np.asarray(angles, dtype=float)
    if a.shape[-1:] != (2,) or not np.isfinite(a).all():
        raise ValueError('Expected two finite absolute tilts')
    out = np.empty((*a.shape[:-1], SIZE, SIZE, 3), dtype='u1')
    image = out.reshape(-1, _PIXELS, 3)
    pairs = a.reshape(-1, 2, 1)
    for j in range(0, len(pairs), 256):
        _render(pairs[j:j+256], image[j:j+256])
    return out


def _centers(images):
    n = len(images)
    pixels = images.reshape(-1, 3)
    contrast = pixels[:, 0].astype(np.int16)-pixels[:, 1]
    where = np.flatnonzero(np.abs(contrast) > _THRESHOLD)
    c = contrast[where]
    group = (where//_PIXELS)*2+(c < 0)
    weights = np.abs(c)-_THRESHOLD
    total = np.bincount(group, weights, minlength=2*n)
    if (total == 0).any():
        raise ValueError('Camera is missing a marker')
    x = np.bincount(group, weights*(where % SIZE))/total
    y = np.bincount(group, weights*(where//SIZE % SIZE))/total
    return np.column_stack((x, y)).reshape(n, 4)


def _features(frames):
    frames = np.asarray(frames)
    if frames.dtype != np.uint8 or frames.shape[-3:] != (SIZE, SIZE, 3):
        raise ValueError('Expected 64 by 64 RGB bytes')
    batch = frames.reshape(-1, _PIXELS, 3)
    features = np.ones((len(batch), 5))
    for j in range(0, len(batch), 256):
        features[j:j+256, :4] = _centers(batch[j:j+256])
    return features.reshape((*frames.shape[:-3], 5))


def fit(seed=4021):
    """Map both measured centroids jointly to sine and cosine of each angle."""
    a = np.random.default_rng(seed).uniform(-np.pi, np.pi, (SAMPLES, 2))
    labels = np.column_stack((np.sin(a), np.cos(a)))
    basis = np.linalg.lstsq(_features(frame(a)), labels, rcond=None)[0]
    return dict(basis=basis.tolist())


def observe(model, frames):
    """Return (..., 2) absolute angles from the two marker colors."""
    readout = _features(frames) @ model['basis']
    return np.arctan2(readout[..., :2], readout[..., 2:])
