"""Calibrate the pendulum camera in both directions from labelled images.

Only frame() renders the simulated mechanism. The encoder interpolates in
measured image coordinates. The decoder interpolates in learned pixel space.
"""
import math

import numpy as np

SIZE = 48
TURN = 4096
BINS = 64
STEP = TURN // BINS
Y, X = np.indices((SIZE, SIZE))
DX, DY = X - 23.5, Y - 23.5


def frame(angle):
    """Synthetic camera only. Angle in radians clockwise from the top."""
    x, y = 19 * math.sin(angle), -19 * math.cos(angle)
    along = np.clip((x * DX + y * DY) / (19 * 19), 0, 1)
    rod = np.clip(1.4 - np.sqrt((DX - along*x)**2 + (DY - along*y)**2), 0, 1)
    bob = np.maximum(0, 1 - ((DX - x)**2 + (DY - y)**2) / (3.8**2))
    intensity = np.where(bob > 0, 72 + 183 * bob**2, 72 * rod)
    return (intensity + 0.5).astype('u1')


def _marker(image):
    """Fixed visual feature. Only the bright marker exceeds the rod's peak."""
    image = np.asarray(image)
    if image.shape != (SIZE, SIZE) or image.dtype != np.uint8:
        raise ValueError('Expected a 48 by 48 uint8 camera frame')
    y, x = np.nonzero(image > 72)
    weights = image[y, x].astype(np.int64) - 72
    total = int(weights.sum())
    if not total:
        raise ValueError('No bright marker in frame')
    return tuple((1024 * int(weights @ a) + total//2) // total for a in (x, y))


def fit():
    """Group eight labelled images per pose. Neither head retains raw samples."""
    centers, pixels = [], []
    for phase in range(0, TURN, STEP):
        images = [frame((phase + offset) * math.tau / TURN)
                  for offset in range(-28, 29, 8)]
        features = np.array([_marker(image) for image in images])
        centers.append(((features.sum(0) + 4) // 8).tolist())
        mean = ((np.sum(images, axis=0, dtype=np.int32) + 4) // 8).ravel()
        # One integer per nonzero pixel, low byte is its intensity.
        pixels.append([int(i*256 + mean[i]) for i in np.flatnonzero(mean)])
    return dict(centers=centers, pixels=pixels)


def observe(model, image):
    """Project onto the local chord of the learned closed curve in pixel space."""
    x, y = _marker(image)
    centers = model['centers']
    k = min(range(BINS), key=lambda i: (x-centers[i][0])**2 + (y-centers[i][1])**2)
    a, b = centers[k-1], centers[(k+1) % BINS]
    dx, dy = b[0]-a[0], b[1]-a[1]
    norm = dx*dx + dy*dy
    dot = dx*(x-centers[k][0]) + dy*(y-centers[k][1])
    return (k*STEP + (2*STEP*dot + norm//2)//norm) % TURN


def decode(model, phase):
    """Predict a full image from a phase token, without access to the camera."""
    k, rem = divmod(int(phase) % TURN, STEP)
    out = np.zeros(SIZE*SIZE, dtype=np.int32)
    for i, weight in ((k, STEP-rem), ((k+1) % BINS, rem)):
        entries = np.asarray(model['pixels'][i], dtype=np.int32)
        out[entries >> 8] += weight * (entries & 255)
    return ((out + STEP//2) // STEP).astype('u1').reshape(SIZE, SIZE)
