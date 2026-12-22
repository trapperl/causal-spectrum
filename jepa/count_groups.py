"""Learn response counts from an unlabeled matrix. No simulator imports."""
from dataclasses import dataclass

import numpy as np

MAX_COUNT = 16
RATIO = 1.8
NEIGHBOR = 20
WIDTH = 1.5


def distances(x, y):
    sq = (x*x).sum(1)[:, None] + (y*y).sum(1)[None, :] - 2*(x @ y.T)
    return np.maximum(sq, 0.)


def project(x):
    """Find a spectral break in variance, without equating rank to group count."""
    mean = x.mean(0)
    c = x - mean
    n, d = x.shape
    gram = c.T @ c if n >= d else c @ c.T
    values, vec = np.linalg.eigh(gram)
    values = np.maximum(values[::-1], 0.)
    empty = np.empty((d, 0))
    if values[0] <= 1.e-12 * n:
        return mean, empty, 0.
    limit = min(MAX_COUNT, len(values)-1, n-2)
    floor = values[0] * 1.e-10
    ratios = values[:limit] / np.maximum(values[1:limit+1], floor)
    rank = int(np.argmax(ratios)) + 1
    ratio = float(ratios[rank-1])
    if ratio < RATIO:
        return mean, empty, ratio
    basis = vec[:, -rank:][:, ::-1]
    if n < d:
        basis = (c.T @ basis) / np.sqrt(values[:rank])
    return mean, basis, ratio


def spectrum(z):
    """Use the same normalized context kernel as docs/context.md with soft weights."""
    sq = distances(z, z)
    np.fill_diagonal(sq, 0.)
    k = min(NEIGHBOR, len(sq)-1)
    width = WIDTH * np.sqrt(np.median(np.partition(sq, k, axis=1)[:, k]))
    width = max(float(width), 0.01 * np.sqrt(sq.mean()), 1.e-10)
    table = np.exp(-0.5 * sq / width**2)
    scale = 1. / np.sqrt(table.sum(1))
    b = scale[:, None] * table * scale[None, :]
    # B is symmetric, so the spectrum of B B^T consists of squared eigenvalues.
    values = np.sort(np.linalg.eigvalsh(b)**2)[::-1][:MAX_COUNT+1]
    gaps = values[:-1] - values[1:]
    count = int(np.argmax(gaps)) + 1
    return count, width, values


def cluster(z, k):
    """Deterministic farthest-first initializations followed by Lloyd updates."""
    if k == 1:
        return z.mean(0, keepdims=True)
    best, cost = None, np.inf
    for start in np.linspace(0, len(z)-1, 5, dtype=int):
        centers = [z[start]]
        nearest = np.full(len(z), np.inf)
        for _ in range(1, k):
            nearest = np.minimum(nearest, ((z-centers[-1])**2).sum(1))
            centers.append(z[nearest.argmax()])
        centers = np.asarray(centers)
        previous = None
        for _ in range(50):
            assignment = distances(z, centers).argmin(1)
            if np.array_equal(previous, assignment):
                break
            previous = assignment
            sizes = np.bincount(assignment, minlength=k)
            sums = np.zeros_like(centers)
            np.add.at(sums, assignment, z)
            valid = sizes > 0
            centers[valid] = sums[valid] / sizes[valid, None]
        sse = distances(z, centers).min(1).sum()
        if sse < cost:
            best, cost = centers, sse
    return best


@dataclass
class Partition:
    mean: np.ndarray
    basis: np.ndarray
    centers: np.ndarray
    ratio: float
    width: float
    eigenvalues: np.ndarray

    @property
    def count(self):
        return len(self.centers)

    def predict(self, x):
        z = (np.asarray(x, dtype=np.float64) - self.mean) @ self.basis
        return distances(z, self.centers).argmin(1)


def discover(x):
    """Both the number of groups and the assignment map are fitted from x."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 3 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError('Need a finite matrix with at least three rows and two columns')
    mean, basis, ratio = project(x)
    z = (x - mean) @ basis
    if basis.shape[1] == 0:
        return Partition(mean, basis, np.zeros((1, 0)), ratio, 0., np.ones(1))
    count, width, values = spectrum(z)
    return Partition(mean, basis, cluster(z, count), ratio, width, values)
