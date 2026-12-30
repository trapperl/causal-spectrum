"""One approved local recording per row. No corpus-specific decoding or labels.

UTF-8 JSONL manifest below runs/. Required fields are id, file and split.
Order all train rows before dev. File is relative to the manifest's directory
or the exact member name inside an explicitly supplied local ZIP archive.
Optional fields are caption (approved free text), start (tick, default 0)
and ticks (decode limit, default 80). Only aligned, self-contained recordings
with both streams are eligible. Omit captions when none are available.
"""
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import weakref
import zipfile

import numpy as np

if __package__:
    from . import data, guard
else:
    import data, guard

HORIZONS, PAST, TEXT = data.HORIZONS, data.PAST, data.TEXT
FPS, SIDE, RATE = 8, 96, 16000
SAMPLES = RATE // FPS
FRAME = SIDE * SIDE * 3
MAX_TICKS = 480
MAX_LINE = 16384
MAX_ROWS = 500_000
ZIP_MEMBER_LIMIT = 128 << 20
MIN_TRAIN = PAST - 1 + max(HORIZONS) + 24
MIN_DEV = PAST + 24 + 8
_rgb, _pcm = data._rgb, data._pcm


def _check(ok):
    if not ok:
        raise ValueError('invalid local recording, manifest or window')


def _unique(items):
    row = dict(items)
    _check(len(row) == len(items))
    return row


def _identity(st):
    _check(stat.S_ISREG(st.st_mode) and 0 < st.st_size < guard.DISK)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _path(value, root):
    path = Path(value).absolute()
    _check(root in path.parents and '..' not in path.parts
           and not any(p.is_symlink() for p in (path, *path.parents)))
    return path


def input_root(project_root=None):
    """Optional common project directory for sibling data and worktrees.

    This applies only to explicit read-only inputs. Output and checkpoint
    directories are always confined to this checkout's private runs folder.
    """
    if project_root is None:
        return guard.ROOT
    root = Path(project_root)
    _check(root.is_absolute() and root.is_dir() and root != Path(root.anchor)
           and root != Path.home() and '..' not in root.parts
           and (root == guard.ROOT or root in guard.ROOT.parents)
           and not any(p.is_symlink() for p in (root, *root.parents)))
    return root


class _Archive:
    """One index, shared read-only. The ZIP reader serializes descriptor seeks."""
    def __init__(self, path):
        self.path = path
        with ExitStack() as stack:
            self.src = stack.enter_context(data.continuous.ordinary(path))
            self.stamp = _identity(os.fstat(self.src.fileno()))
            self.zip = stack.enter_context(zipfile.ZipFile(self.src))
            self.verify()
            entries = self.zip.infolist()
            _check(len(entries) <= MAX_ROWS)
            self.names = Counter(e.filename for e in entries)
            self.offsets = Counter(e.header_offset for e in entries)
            self.close = weakref.finalize(self, stack.pop_all().close)

    def verify(self):
        _check(self.stamp == _identity(os.fstat(self.src.fileno()))
               == _identity(self.path.stat(follow_symlinks=False)))

    def member(self, name):
        _check(self.names[name] == 1 and '\\' not in name and ':' not in name
               and all(p not in ('', '.', '..') for p in name.split('/')))
        z = self.zip.getinfo(name)
        _check(z.orig_filename == name and not z.is_dir() and not z.external_attr & 0x418
               and stat.S_IFMT(z.external_attr >> 16) in (0, stat.S_IFREG)
               and not z.flag_bits & 0x2061
               and z.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
               and 0 < z.file_size <= ZIP_MEMBER_LIMIT
               and 0 < z.compress_size <= ZIP_MEMBER_LIMIT + guard.MIB
               and self.offsets[z.header_offset] == 1
               and 0 <= z.header_offset < self.stamp[2] - z.compress_size)
        return z

    @contextmanager
    def stream(self, name):
        self.verify()
        z = self.member(name)
        # Finish the CRC-checked read before handing FFmpeg a seekable input.
        # A compressed recording exists only in an anonymous memory file.
        with os.fdopen(os.memfd_create('clip'), 'w+b', buffering=0) as clip:
            with self.zip.open(z) as src:
                while chunk := src.read(256 << 10):
                    _check(clip.tell() + len(chunk) <= z.file_size)
                    _check(clip.write(chunk) == len(chunk))
            _check(clip.tell() == z.file_size)
            self.verify()
            clip.seek(0)
            yield clip
            self.verify()


def _decode(src, start, ticks, minimum):
    """One seekable local input. Bound raw outputs by time, size and ticks."""
    seconds = str(ticks / FPS)
    # Use an anonymous Linux descriptor for audio. No raw files, second
    # demux, stderr mixed with samples or queue of recordings in memory.
    with os.fdopen(os.memfd_create('pcm'), 'w+b', buffering=0) as pcm:
        cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-xerror',
               '-max_alloc', str(128 << 20), '-max_pixels', str(4096 * 2160),
               '-protocol_whitelist', 'file,pipe',
               '-format_whitelist', 'mov,matroska,avi,mpegts',
               '-threads', '1', '-filter_threads', '1',
               '-ss', str(start / FPS), '-t', seconds, '-i', 'file:/proc/self/fd/0',
               '-map', '0:v:0', '-vf', f'fps={FPS},scale={SIDE}:{SIDE}:flags=area',
               '-t', seconds, '-frames:v', str(ticks), '-pix_fmt', 'rgb24',
               '-threads', '1', '-f', 'rawvideo', 'pipe:1',
               '-map', '0:a:0', '-ac', '1', '-ar', str(RATE), '-t', seconds,
               '-f', 's16le', f'pipe:{pcm.fileno()}']
        pixels = subprocess.run(cmd, stdin=src, stdout=subprocess.PIPE, check=True,
                                pass_fds=(pcm.fileno(),), stderr=subprocess.DEVNULL,
                                env={'PATH': os.environ.get('PATH', os.defpath)},
                                timeout=60).stdout
        nbytes = os.fstat(pcm.fileno()).st_size
        _check(len(pixels) % FRAME == 0 and len(pixels) <= ticks * FRAME
               and nbytes % 2 == 0)
        # Resampling can emit surplus samples at FFmpeg's time boundary.
        # Read only complete, aligned ticks in the window. Never pad.
        n = min(ticks, len(pixels) // FRAME, nbytes // (SAMPLES * 2))
        _check(minimum <= n <= ticks)
        samples = os.pread(pcm.fileno(), n * SAMPLES * 2, 0)
        _check(len(samples) == n * SAMPLES * 2)
    rgb = np.frombuffer(pixels, np.uint8, count=n * FRAME).reshape(n, SIDE, SIDE, 3)
    sound = np.frombuffer(samples, '<i2').reshape(n, SAMPLES).astype(np.int16, copy=False)
    return rgb, sound


class Tape:
    """Index metadata only. Recheck file identity around each actual decode."""
    def __init__(self, manifest, archive=None, project_root=None):
        self.manifest = path = _path(manifest, guard.RUNS)
        source_root = input_root(project_root)
        self.archive = None if archive is None else _path(archive, source_root)
        self._zip = None if self.archive is None else _Archive(self.archive)
        self._rows = []
        self.train_count = self.media_bytes = 0
        ids, files, captions = set(), set(), []
        has_dev = False
        digest = hashlib.sha256(b'CS175-96-8Hz-16kHz-v1\0')
        with io.BufferedReader(data.continuous.ordinary(path)) as src:
            metadata = _identity(os.fstat(src.fileno()))
            _check(metadata[2] <= 256 * guard.MIB)
            if self._zip:
                _check(self._zip.stamp[:2] != metadata[:2])
                self.media_bytes = self._zip.stamp[2]
                digest.update(b'zip\0')
            while line := src.readline(MAX_LINE + 1):
                _check(len(line) <= MAX_LINE and len(self._rows) < MAX_ROWS)
                row = json.loads(line.decode('utf-8'), object_pairs_hook=_unique)
                _check(type(row) is dict and {'id', 'file', 'split'} <= row.keys()
                       <= {'id', 'file', 'split', 'caption', 'start', 'ticks'})
                uid, name, split = row['id'], row['file'], row['split']
                train = split == 'train'
                _check((train and not has_dev) or split == 'dev')
                has_dev |= not train
                _check(type(uid) in (str, int) and str(uid).strip()
                       and str(uid).strip() not in ids)
                ids.add(str(uid).strip())
                _check(type(name) is str and name.strip() and not Path(name).is_absolute()
                       and '\0' not in name and '..' not in Path(name).parts)
                if self._zip:
                    member = self._zip.member(name)
                    stamp = self._zip.stamp + (member.header_offset, member.compress_type,
                                              member.compress_size, member.file_size, member.CRC)
                    key = name
                else:
                    file = _path(path.parent / name, path.parent)
                    stamp = _identity(file.stat(follow_symlinks=False))
                    _check(stamp[:2] != metadata[:2])
                    self.media_bytes += stamp[2]
                    key = stamp[:2]
                _check(key not in files)
                files.add(key)
                caption = row.get('caption', '')
                start, ticks = row.get('start', 0), row.get('ticks', 80)
                _check(type(caption) is str and type(start) is int and 0 <= start < 2**31
                       and type(ticks) is int and (MIN_TRAIN if train else MIN_DEV) <= ticks <= MAX_TICKS)
                captions.append(caption.encode('utf-8') if caption.strip() else b'')
                self._rows.append((name, stamp, start, ticks))
                self.train_count += int(train)
                digest.update(line)
                digest.update(json.dumps(stamp).encode('ascii'))
            _check(metadata == _identity(os.fstat(src.fileno())))
        if self._zip:
            self._zip.verify()
        _check(0 < self.train_count < len(self))
        self.captions = tuple(captions)
        self.digest = digest.hexdigest()

    def __len__(self):
        return len(self._rows)

    def read(self, i):
        _check((type(i) is int or isinstance(i, np.integer)) and 0 <= int(i) < len(self))
        i = int(i)
        name, stamp, start, ticks = self._rows[i]
        minimum = MIN_TRAIN if i < self.train_count else MIN_DEV
        if self._zip:
            with self._zip.stream(name) as src:
                rgb, sound = _decode(src, start, ticks, minimum)
        else:
            with data.continuous.ordinary(self.manifest.parent / name) as src:
                _check(_identity(os.fstat(src.fileno())) == stamp)
                rgb, sound = _decode(src, start, ticks, minimum)
                _check(_identity(os.fstat(src.fileno())) == stamp)
        text = np.zeros(TEXT, np.int64)
        raw = np.frombuffer(self.captions[i][:TEXT], np.uint8)
        text[:raw.size] = raw
        text[:raw.size] += 1
        return rgb, sound, text


def windows(record, starts, horizons):
    """Aligned histories and future packets, restricted to one recording."""
    rgb, pcm, text = record
    n = len(rgb)
    _check(rgb.dtype == np.uint8 and rgb.shape == (n, SIDE, SIDE, 3)
           and pcm.dtype == np.int16 and pcm.shape == (n, SAMPLES)
           and text.dtype == np.int64 and text.shape == (TEXT,))
    starts, horizons = np.asarray(starts), np.asarray(horizons)
    _check(starts.ndim == 1 and 0 < len(starts) <= 192 and horizons.shape == starts.shape
           and starts.dtype.kind in 'ui' and horizons.dtype.kind in 'ui'
           and np.all((0 <= starts) & (starts < n)) and np.isin(horizons, HORIZONS).all())
    past = starts.astype(np.int64)[:, None] + np.arange(PAST)
    h = horizons.astype(np.int64)
    future = past[:, -1] + h
    _check((future < n).all())
    return (_rgb(rgb[past]), _pcm(pcm[past]), np.repeat(text[None], len(h), axis=0), h,
            _rgb(rgb[future]), _pcm(pcm[future]))


def visible(path, horizon):
    """A private local clip supplies exactly the initial two seconds, no text."""
    _check(type(horizon) is int and horizon in HORIZONS)
    with data.continuous.ordinary(_path(path, guard.ROOT)) as src:
        stamp = _identity(os.fstat(src.fileno()))
        rgb, pcm = _decode(src, 0, PAST, PAST)
        _check(stamp == _identity(os.fstat(src.fileno())))
    return (_rgb(rgb[None]), _pcm(pcm[None]), np.zeros((1, TEXT), np.int64),
            np.array([horizon], np.int64))
