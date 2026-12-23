"""Common front end for synchronized signed-byte streams. No modality metadata."""
import numpy as np


def unpack(samples):
    if samples.ndim != 3 or samples.dtype != np.int8 or not samples.size:
        raise ValueError('Expected nonempty signed-byte sequences')
    # One common scale for all channels. The two low bits carry mainly jitter.
    words = samples.view(np.uint8)
    upper = words >> 2
    return (upper != 0) & (upper != 63), words >> 7


def describe(samples, pairs=True):
    """Use common activity patterns to propose relative signs within a group.

    Each individual column is available to both variants. Among synchronous
    columns compare each sign to that of the first column. Deduplicate on
    the training set alone. The positions in a signed byte remain known.
    """
    active, sign = unpack(samples)
    clusters = {}
    for j in range(samples.shape[-1]):
        key = np.packbits(active[:,:,j]).tobytes()
        clusters.setdefault(key, []).append(j)
    tests, seen = [], set()
    for js in clusters.values():
        ref = js[0]
        for j in js:
            candidates = [[j]] + ([[ref,j]] if pairs and j != ref else [])
            for cols in candidates:
                value = sign[:,:,cols[0]]
                if len(cols) == 2:
                    value = value ^ sign[:,:,cols[1]]
                code = (value + 1) * active[:,:,j]
                key = code.tobytes()
                if key not in seen and code.any():
                    tests.append(cols)
                    seen.add(key)
    return dict(width=samples.shape[-1], clusters=list(clusters.values()), tests=tests)


def encode(front, samples):
    active, sign = unpack(samples)
    if front['width'] != samples.shape[2]:
        raise ValueError('The input layout has changed')
    result = np.zeros((*samples.shape[:2], len(front['tests'])), np.uint8)
    for k, cols in enumerate(front['tests']):
        j = cols[0]
        keep, value = active[:,:,j], sign[:,:,j]
        if len(cols) == 2:
            i = cols[1]
            keep = keep & active[:,:,i]
            value = value ^ sign[:,:,i]
        result[:,:,k] = (1 + value) * keep
    return result
