"""Stream only the allowed prefix of the prepared continuous training tape.

The JSON arguments are explicit local paths. The private digest identifies
the source order, boundaries and caption metadata, not the media contents.
"""
import hashlib
import json
import os
from pathlib import Path
import stat

if __package__:
    from .stream import HEADER, check
else:
    from stream import HEADER, check


COUNT = 1600
FRAMES = 647511
RGB = 32 * 32 * 3
PCM = 1000 * 2


def ordinary(path):
    path = Path(path)
    check(not any(p.is_symlink() for p in path.parents), 'symlink in training path')
    check(not path.is_symlink(), 'symlinked training file')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        check(stat.S_ISREG(os.fstat(fd).st_mode), 'expected a regular training file')
        return os.fdopen(fd, 'rb', buffering=0)
    except BaseException:
        os.close(fd)
        raise


def records(path, count):
    # The same JSON file can contain the scoring captions. Read exactly
    # through the last admitted object in the array and close the JSON
    # prefix locally. Quoted braces and escaped quotes are payload.
    buf = bytearray()
    depth = rows = 0
    array = quote = None
    escape = key = False
    with ordinary(path) as src:
        while rows < count:
            c = src.read(1)
            check(c, 'short training index')
            buf.extend(c)
            if quote is not None:
                if escape:
                    escape = False
                elif c == b'\\':
                    escape = True
                elif c == b'"':
                    key = depth == 1 and buf[quote:] == b'"clips"'
                    quote = None
            elif c == b'"':
                quote = len(buf) - 1
            elif c in (b'[', b'{'):
                if c == b'[' and array is None and (depth == 0 or (depth == 1 and key)):
                    array = depth + 1
                depth += 1
            elif c in (b']', b'}'):
                depth -= 1
                check(depth > 0 and (array is None or depth >= array), 'short training index')
                if c == b'}' and depth == array:
                    rows += 1
    entries = json.loads(buf + (b']' if array == 1 else b']}'))
    if isinstance(entries, dict):
        entries = entries.get('clips')
    check(isinstance(entries, list) and len(entries) == count, 'invalid training index')
    return entries


def identity(src, minimum):
    st = os.fstat(src.fileno())
    check(st.st_size >= minimum, 'short training media')
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def write(out, data):
    check(out.write(data) == len(data), 'short packet write')


def frame(src, index, size):
    # Avoid buffered reads beyond the last permitted frame, even by one byte.
    raw = os.pread(src.fileno(), size, index * size)
    check(len(raw) == size, 'short media frame')
    return raw


class Tape:
    def __init__(self, directory, index_path, captions_path, *, count=COUNT, frames=FRAMES,
                 caption_cuts=()):
        check(type(count) is int and 0 < count <= COUNT and
              type(frames) is int and count <= frames <= FRAMES, 'invalid training limits')
        index = records(index_path, count)
        captions = records(captions_path, count)
        seen = set()
        metadata = []
        self.ends = [0]
        for item, text in zip(index, captions):
            check(isinstance(item, dict) and isinstance(text, dict), 'invalid training item')
            cid = item.get('id')
            check(((type(cid) is str and cid.strip()) or type(cid) is int)
                  and type(text.get('id')) is type(cid) and text['id'] == cid
                  and cid not in seen, 'missing, mismatched or duplicate training id')
            seen.add(cid)
            start, length = item.get('first'), item.get('frames')
            check(type(start) is int and start == self.ends[-1] and
                  type(length) is int and 0 < length <= frames - start,
                  'invalid or noncontiguous frame range')
            self.ends.append(start + length)
            av = text.get('av')
            check(isinstance(av, list) and all(isinstance(s, str) for s in av),
                  'invalid training captions')
            metadata.append([cid, start, length, av])
        check(self.ends[-1] == frames, 'wrong training frame count')
        digest = hashlib.sha256(b'CSWORLD8-continuous-v1\0')
        digest.update(json.dumps(metadata, ensure_ascii=False, separators=(',', ':')).encode())
        self.digest = digest.hexdigest()

        # Default (171): reserve all first captions in the prefix at once.
        # For a split learner (172), no later split may shape earlier inputs.
        # Carry reservations and actual selections forward across boundaries.
        used = set()
        self.captions = []
        begin = 0
        for end in (*caption_cuts, count):
            check(type(end) is int and begin < end <= count, 'invalid caption split')
            part = metadata[begin:end]
            used.update(av[0] for _, _, _, av in part if av)
            for _, _, _, av in part:
                selected = next((s for s in av[1:] if s.strip() and s not in used), '')
                used.add(selected)
                self.captions.append(selected.encode('utf-8'))
            begin = end

        self.rgb = Path(directory) / 'train.rgb'
        self.pcm = Path(directory) / 'train.pcm'
        self._frames = frames
        with ordinary(self.rgb) as rgb, ordinary(self.pcm) as pcm:
            self._media = self._identity(rgb, pcm)

    def _identity(self, rgb, pcm):
        return identity(rgb, self._frames * RGB), identity(pcm, self._frames * PCM)

    def emit(self, start, stop, out):
        """Emit complete sources in [start, stop) without resetting rotation."""
        check(type(start) is int and type(stop) is int and
              0 <= start < stop <= len(self.captions), 'bad training range')
        with ordinary(self.rgb) as rgb, ordinary(self.pcm) as pcm:
            check(self._identity(rgb, pcm) == self._media, 'training media changed')
            for i in range(start, stop):
                write(out, b'B')
                text = self.captions[i]
                if text and i % 2 == 0:
                    write(out, HEADER.pack(b'T', 1, len(text)) + text)
                for j in range(self.ends[i], self.ends[i+1]):
                    write(out, HEADER.pack(b'I', 96, RGB) + frame(rgb, j, RGB))
                    write(out, HEADER.pack(b'S', 2, PCM) + frame(pcm, j, PCM))
                if text and i % 2:
                    write(out, HEADER.pack(b'T', 1, len(text)) + text)
                write(out, b'E')
            check(self._identity(rgb, pcm) == self._media, 'training media changed')
