"""Optional local evaluation reader, constructed only after owner confirmation.

This is a disjoint view of 61 more training recordings. The ordinary training
tape and its caption reservations never see this view.
"""
import hashlib
import json

import numpy as np

if __package__:
    from . import data
else:
    import data


continuous = data.continuous
check = continuous.check
FIRST, STOP = 1600, 1661
BOUNDARY = 647511


def _metadata(index_path, captions_path):
    # Unbuffered reads through the closing brace of object 1661 only.
    index = continuous.records(index_path, STOP)
    words = continuous.records(captions_path, STOP)
    rows, seen = [], set()
    for item, text in zip(index, words):
        check(isinstance(item, dict) and isinstance(text, dict), 'invalid evaluation item')
        cid = item.get('id')
        check(((type(cid) is str and cid.strip()) or type(cid) is int)
              and type(text.get('id')) is type(cid) and text['id'] == cid
              and cid not in seen, 'invalid evaluation id')
        seen.add(cid)
        start, length = item.get('first'), item.get('frames')
        check(type(start) is int and type(length) is int and length > 0,
              'invalid evaluation interval')
        av = text.get('av')
        check(isinstance(av, list) and all(isinstance(s, str) for s in av),
              'invalid evaluation captions')
        rows.append([cid, start, length, av])
    return rows


def _digest(tag, rows):
    h = hashlib.sha256(tag)
    for part in json.JSONEncoder(ensure_ascii=False, separators=(',', ':')).iterencode(rows):
        h.update(part.encode('utf-8'))
    return h.hexdigest()


class Evaluation:
    """Read one recording by global ordinal. No training or emission methods."""
    def __init__(self, tape, index_path, captions_path):
        check(len(tape) == FIRST and len(tape.ends) == FIRST+1
              and tape.ends[0] == 0 and tape.ends[-1] == BOUNDARY,
              'incorrect training boundary')
        rows = _metadata(index_path, captions_path)
        for i, (_, start, length, _) in enumerate(rows[:FIRST]):
            check((start, start+length) == tape.ends[i:i+2], 'training interval changed')
        # Bind all earlier IDs and caption alternatives, including unselected
        # ones. The serialization here must match continuous.Tape exactly.
        check(_digest(b'CSWORLD8-continuous-v1\0', rows[:FIRST]) == tape._base.digest,
              'training metadata changed')
        ends, captions = [BOUNDARY], []
        for _, start, length, av in rows[FIRST:]:
            check(start == ends[-1] and length*(continuous.RGB+continuous.PCM) <= 512 << 20,
                  'noncontiguous or oversized evaluation interval')
            ends.append(start+length)
            selected = next((s for s in av if s.strip()), '')
            captions.append(selected.encode('utf-8')[:data.TEXT])
        self._ends, self._captions = tuple(ends), tuple(captions)
        self._rgb, self._pcm = tape.rgb, tape.pcm
        self._media = tape._base._media
        with continuous.ordinary(self._rgb) as rgb, continuous.ordinary(self._pcm) as pcm:
            self._verify(rgb, pcm)
        self.digest = _digest(b'neural-173-tail-v1\0', [tape.digest, rows[FIRST:]])

    def _verify(self, rgb, pcm):
        identity = (continuous.identity(rgb, self._ends[-1]*continuous.RGB),
                    continuous.identity(pcm, self._ends[-1]*continuous.PCM))
        check(identity == self._media, 'evaluation media changed')

    def __len__(self):
        return len(self._captions)

    def read(self, i):
        check((type(i) is int or isinstance(i, np.integer)) and FIRST <= i < STOP,
              'record outside evaluation interval')
        j = int(i)-FIRST
        start, stop = self._ends[j:j+2]
        n = stop-start
        with continuous.ordinary(self._rgb) as rgb, continuous.ordinary(self._pcm) as pcm:
            self._verify(rgb, pcm)
            pixels = data._read(rgb, start, n, continuous.RGB)
            audio = data._read(pcm, start, n, continuous.PCM)
            self._verify(rgb, pcm)
        image = np.frombuffer(pixels, np.uint8).reshape(n, 32, 32, 3)
        sound = np.frombuffer(audio, '<i2').reshape(n, 1000).astype(np.int16, copy=False)
        text = np.zeros(data.TEXT, dtype=np.int64)
        raw = np.frombuffer(self._captions[j], np.uint8)
        text[:raw.size] = raw
        text[:raw.size] += 1
        return image, sound, text
