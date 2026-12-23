"""Exclusive local runs and crash-safe reports on Linux or WSL."""
from contextlib import contextmanager, ExitStack
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zlib


RUNS = Path(__file__).resolve().parents[1] / 'runs'


@contextmanager
def _exclusive(path, flags):
    fd = os.open(path, flags | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another run holds {path.name}') from exc
        yield
    finally:
        # Keep the lock file in place so contenders always lock the same inode.
        os.close(fd)


@contextmanager
def lock(out, gpu_lock=None):
    """Lock an output directory and optionally a shared GPU lock file."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(_exclusive(out, os.O_RDONLY | os.O_DIRECTORY))
        if gpu_lock is not None:
            path = Path(gpu_lock)
            if not path.parent.resolve().is_relative_to(RUNS):
                raise ValueError('The GPU lock must be under project runs/')
            path.parent.mkdir(parents=True, exist_ok=True)
            stack.enter_context(_exclusive(path, os.O_CREAT | os.O_RDWR))
        yield


def _atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = NamedTemporaryFile(dir=path.parent, prefix='.night-', delete=False)
    try:
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path, obj):
    """Replace a plain JSON report only after writing the whole file."""
    _atomic(path, (json.dumps(obj, indent=2, allow_nan=False) + '\n').encode())


def _digest(obj):
    return sha256(json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def checkpoint(path, obj):
    """Write a gzip JSON object with an internal checksum for local recovery."""
    if not isinstance(obj, dict):
        raise ValueError('Expected a checkpoint dictionary')
    wrapper = dict(sha256=_digest(obj), data=obj)
    body = json.dumps(wrapper, separators=(',', ':'), allow_nan=False).encode()
    _atomic(path, gzip.compress(body, compresslevel=3, mtime=0))


def restore(path):
    """Reject corrupt or incomplete checkpoints. Caller verifies run identity."""
    data = Path(path).read_bytes()
    try:
        wrapper = json.loads(gzip.decompress(data))
        if (not isinstance(wrapper, dict) or set(wrapper) != {'sha256', 'data'}
                or not isinstance(wrapper['data'], dict)
                or wrapper['sha256'] != _digest(wrapper['data'])):
            raise ValueError('Bad envelope or checksum')
    except (gzip.BadGzipFile, EOFError, zlib.error, ValueError) as exc:
        raise ValueError(f'Invalid checkpoint {Path(path).name}') from exc
    return wrapper['data']
