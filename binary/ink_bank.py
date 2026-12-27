"""Strict local inputs for drawing repair. No learned piece fallback.

Coordinate i is row-major on a 28 by 28 image and occupies bit i. The
manifest records the exporter's attestations. Its contents alone cannot
establish how the pieces were discovered or which images the exporter saw.
"""
import json
from pathlib import Path


ANIMALS = tuple('bird cat dog frog horse elephant fish giraffe rabbit butterfly'.split())


def _reject_number(_):
    raise ValueError('piece exports require integer coordinates')


def _unique_fields(items):
    record = dict(items)
    if len(record) != len(items):
        raise ValueError('duplicate field in piece export')
    return record


def load_pieces(path):
    """Keep Claude's original ordering, accepting overlaps and uncovered pixels."""
    with Path(path).open(encoding='utf-8') as stream:
        record = json.load(stream, object_pairs_hook=_unique_fields,
                           parse_float=_reject_number, parse_constant=_reject_number)
    fields = {'format', 'source', 'training_only', 'integer_only', 'pieces'}
    if type(record) is dict and type(record.get('note')) is str:
        record.pop('note')
    if (type(record) is not dict or set(record) != fields
            or record['format'] != 'causal-spectrum-pieces-v1'
            or record['source'] != 'claude-unforced'
            or record['training_only'] is not True or record['integer_only'] is not True):
        raise ValueError('expected the integer training-only Claude unforced export')
    pieces = record['pieces']
    if type(pieces) is not list or len(pieces) != 79:
        raise ValueError('expected exactly 79 pieces')
    seen = set()
    for group in pieces:
        if (type(group) is not list or not group or
                any(type(i) is not int or not 0 <= i < 784 for i in group)):
            raise ValueError('each piece requires pixel offsets in 0..783')
        key = frozenset(group)
        if len(key) != len(group) or key in seen:
            raise ValueError('duplicate coordinate or duplicate piece')
        seen.add(key)
    return tuple(tuple(group) for group in pieces)


def bank(folder, smoke=False):
    """Read only the selected Quick Draw train and development rows.

    Duplicates are exact bitmaps *after* thresholding, across all classes.
    Keep the first occurrence in original permutation order within class.
    All classes' training rows take precedence over every development row.
    A dropped row is never replaced by looking beyond the selected ranges.
    """
    import numpy as np

    folder = Path(folder)
    train, dev = (64, 8) if smoke else (2048, 128)
    data = {}
    for i, animal in enumerate(ANIMALS):
        x = np.load(folder.joinpath(animal + '.npy'), mmap_mode='r', allow_pickle=False)
        if (not isinstance(x, np.memmap) or x.dtype != np.uint8
                or x.shape[1:] not in ((784,), (28, 28)) or len(x) < 1400 + train):
            raise ValueError('expected full Quick Draw uint8 images for ' + animal)
        # Preserve the existing per-animal integer permutation. Positions
        # 0..999 are reserved. Permuting indices never reads their images.
        order = np.random.default_rng(i).permutation(len(x))

        def take(start, count):
            pixels = x[order[start:start + count]].reshape(count, 784)
            packed = np.packbits(pixels >= 100, axis=1, bitorder='little')
            return [int.from_bytes(bits.tobytes(), 'little') for bits in packed]

        data[animal] = (take(1400, train), take(1000, dev))

    seen = set()
    for split in (0, 1):
        for animal, pair in data.items():
            unique = []
            for image in pair[split]:
                if image not in seen:
                    seen.add(image)
                    unique.append(image)
            if not unique:
                raise ValueError('no unique images remain in a split for ' + animal)
            pair[split][:] = unique
    return data
