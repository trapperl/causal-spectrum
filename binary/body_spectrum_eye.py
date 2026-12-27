"""Integer observation from a complete, uniformly labelled turn.

Each pixel's context row is its byte at every calibration label. Equality
allows exact substitution on those images only (docs/context.md). Probes
separate the labelled views by ordered disagreement (binary/SPECTRUM.md).
The local interpolation between labels is an empirical assumption.
"""
import numpy as np


TURN = 4096
STEP = 8
VIEWS = TURN // STEP
SHAPE = (48, 48)


def _probes(rows, labels):
    # Keep each unresolved pair once. Twice the number separated at a
    # candidate pixel equals the sum of n² - sum(n_i²) over surviving groups.
    left, right = np.triu_indices(VIEWS, k=1)
    chosen, gains, witnesses = [], [], []
    while len(left):
        score = np.zeros(len(rows), dtype=np.int64)
        for start in range(0, len(left), 256):
            batch = slice(start, start + 256)
            different = rows[:, left[batch]] != rows[:, right[batch]]
            score += np.count_nonzero(different, axis=1)
        j = int(score.argmax())
        if not score[j]:
            raise ValueError("distinct phase labels have identical camera frames")
        chosen.append(j)
        gains.append(2 * int(score[j]))
        split = rows[j, left] != rows[j, right]
        k = int(split.argmax())
        a, b = left[k], right[k]
        witnesses.append((int(labels[a]), int(labels[b]), int(rows[j, a]), int(rows[j, b])))
        left, right = left[~split], right[~split]
    return chosen, gains, witnesses


class Eye:
    def __init__(self, rows, representatives, labels):
        chosen, gains, witnesses = _probes(rows, labels)
        self._pixels = representatives[chosen]
        self._codes = rows[chosen].astype(np.int32)
        self._offset = int(labels[0])
        self._local = []
        # A measured contrast must point the same way on both sides of a
        # label. Weight by its weaker observed change. This gives little
        # influence to a sudden jump seen in only one of the two intervals.
        for k in range(VIEWS):
            center = rows[:, k].astype(np.int64)
            before = center - rows[:, k-1]
            after = rows[:, (k+1) % VIEWS] - center
            active = np.flatnonzero(before * after > 0)
            weights = np.sign(before[active]) * np.minimum(
                abs(before[active]), abs(after[active]))
            self._local.append((representatives[active], center[active], weights,
                                int(weights @ before[active]), int(weights @ after[active])))
        counts = [len(r[0]) for r in self._local]
        self._audit = dict(
            calibration_views=VIEWS, input_pixels=SHAPE[0] * SHAPE[1],
            pixel_classes=len(rows),
            varying_classes=int(np.count_nonzero(np.ptp(rows, axis=1))),
            probe_pixels=self._pixels.tolist(),
            ordered_pairs_separated=gains,
            witness_labels_and_bytes=witnesses,
            min_local_classes=min(counts), max_local_classes=max(counts))

    def audit(self):
        """Witness entries give two phase labels and their probe byte values."""
        return {k: list(v) if isinstance(v, list) else v for k, v in self._audit.items()}

    def observe(self, image):
        """Return a phase tick. No geometry or renderer calls enter the fit or observation."""
        image = np.asarray(image)
        if image.shape != SHAPE or image.dtype != np.uint8:
            raise ValueError("expected a 48 by 48 uint8 camera frame")
        values = image.reshape(-1)
        distance = np.abs(self._codes - values[self._pixels, None]).sum(axis=0)
        k = int(distance.argmin())
        pixels, baseline, weights, backward, forward = self._local[k]
        # All products and sums fit int64 even for 2304 contrasts of 255.
        shift = int(weights @ (values[pixels] - baseline))
        scale = backward if shift < 0 else forward
        delta = (STEP * shift + scale // 2) // scale if scale else 0
        return (self._offset + k * STEP + max(-STEP, min(STEP, delta))) % TURN


def fit(images, labels):
    """Fit from 512 complete, labelled uint8 images at intervals of eight ticks."""
    images, labels = np.asarray(images), np.asarray(labels)
    if images.shape != (VIEWS,) + SHAPE or images.dtype != np.uint8:
        raise ValueError("expected 512 uint8 camera frames of shape (48, 48)")
    if (labels.shape != (VIEWS,) or labels.dtype.kind not in "iu" or
            np.any(labels < 0) or np.any(labels >= TURN)):
        raise ValueError("expected integer phase labels in one turn")
    order = np.argsort(labels)
    labels = labels[order].astype(np.int64)
    if np.any(np.diff(labels) != STEP):
        raise ValueError("phase labels must be spaced eight ticks apart")
    # Sorting by entire signatures supplies reproducible, location-free tie breaks.
    contexts = images[order].reshape(VIEWS, -1).T
    rows, representatives = np.unique(contexts, axis=0, return_index=True)
    return Eye(rows, representatives, labels)
