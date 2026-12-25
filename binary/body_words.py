"""Learn the next UTF-8 byte from six previous bytes, pose and motion.

The simulator supplies synthetic captions during training and for evaluation.
Only the learned integer vote tables and visual features are used at inference.
"""
import numpy as np

import shared_tables


def _sector(phase):
    """Clockwise phase in 1/4096 turn. Allow a small arc near each vertical."""
    angle = (int(phase) + 128) % 4096
    return int(angle >= 256) + int(angle >= 2048) + int(angle >= 2304)


def _motion(speed):
    return 0 if int(speed) < -4 else 2 if int(speed) > 4 else 1


def _label(sector, motion):
    place = ('top', 'right', 'bottom', 'left')[sector]
    relation = 'on' if sector % 2 else 'near'
    if motion == 1:
        verb = 'still'
    elif sector % 2 == 0:
        verb = 'moving'
    else:
        verb = 'rising' if (sector == 1) == (motion == 0) else 'falling'
    return f'The bob is {verb} {relation} the {place}.'


def describe(phase, speed):
    """Synthetic reference for training or scoring, never called by caption()."""
    return _label(_sector(phase), _motion(speed))


def fit(phase, speed):
    """Train on aligned integer phase and speed samples. Return a JSON checkpoint."""
    phase, speed = np.asarray(phase), np.asarray(speed)
    if (not phase.size or phase.shape != speed.shape
            or phase.dtype.kind not in 'iu' or speed.dtype.kind not in 'iu'):
        raise ValueError('Expected matching nonempty integer samples')
    # Stratify by scene. Cap repeated identical captions while retaining rare
    # motion/pose combinations. No absent training context gets an example.
    angle = (phase.astype(np.int64).ravel() + 128) % 4096
    sector = np.searchsorted([256, 2048, 2304], angle, side='right')
    motion = np.searchsorted([-4, 5], speed.ravel(), side='right')
    counts = np.minimum(32, np.bincount(3 * sector + motion, minlength=12))
    texts = {i: _label(*divmod(i, 3)).encode() for i in np.flatnonzero(counts)}
    alphabet = sorted(set(b''.join(texts.values())))
    rows, labels, repeats = [], [], []
    for i, text in texts.items():
        history = [0] * 6
        for byte in text:
            rows.append((*history, *divmod(i, 3)))
            labels.append(alphabet.index(byte))
            repeats.append(counts[i])
            history = [labels[-1] + 1] + history[:5]
    # Six bytes distinguish “The bo” from “the bo”. Reserve two IDs for
    # left padding and bytes outside the observed alphabet.
    six = tuple(range(6))
    groups = [(0, 1), six, (*six, 6), (*six, 7), (*six, 6, 7)]
    model = shared_tables.fit(
        np.repeat(np.asarray(rows, dtype=np.uint8), repeats, axis=0),
        np.repeat(np.asarray(labels, dtype=np.uint8), repeats),
        groups, len(alphabet) + 2, len(alphabet))

    def sparse(votes):
        return [(int(i), int(votes[i])) for i in np.flatnonzero(votes)]

    return dict(chars=bytes(alphabet).decode('ascii'), groups=model.groups,
                samples=counts.tolist(), prior=model.prior.tolist(),
                tables=[{str(k): sparse(v) for k, v in zip(keys, votes)}
                        for keys, votes in model.tables])


def scores(model, phase, speed, prefix):
    """Return raw next-byte votes over the training alphabet (all ASCII)."""
    alphabet = model['chars'].encode()
    history = [alphabet.index(b) + 1 if b in alphabet else len(alphabet) + 1
               for b in prefix.encode()[-6:][::-1]]
    context = (*history, *([0] * (6 - len(history))), _sector(phase), _motion(speed))
    votes = model['prior'].copy()
    for group, table in zip(model['groups'], model['tables'], strict=True):
        key = 0
        for index in group:
            key = key * (len(alphabet) + 2) + context[index]
        for i, vote in table.get(str(key), ()):
            votes[i] += vote
    return dict(zip(model['chars'], votes, strict=True))


def caption(model, phase, speed):
    """Greedy decoding. Keep a length limit even if the model fails to stop."""
    prefix = ''
    for _ in range(64):
        votes = scores(model, phase, speed, prefix)
        byte = max(votes, key=votes.get)
        prefix += byte
        if byte == '.':
            break
    return prefix
