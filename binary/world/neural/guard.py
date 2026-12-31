"""Local single-worker resource guard and durable, no-retry training cursor."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / 'runs'
GIB = 1 << 30
MIB = 1 << 20
DISK = 20_000_000_000
SLOT = GIB
LARGE_SLOT = 1536*MIB
# 175 has a separate locally confirmed allocation. The original guard
# keeps the previous contract for every 173/174 invocation.
DISK175 = 22_000_000_000
# Optional 176 limit for retaining the stopped pair. Requires separate
# local approval. Existing jobs and the large-pair default stay unchanged.
DISK176 = 23_000_000_000
# Separate, fresh output only. This limit still requires owner approval.
DISK183 = 25_000_000_000
ALLOC175 = 18*GIB
GPU175 = 20*GIB
HOST175 = 12*GIB  # retain 4 GiB of the 16 GiB host budget for decoder and OS
RESERVE = 128 * MIB
WALL = 8*3600 + 50*60
CHUNK = 24*60
NS = 1_000_000_000
now = time.monotonic_ns
_verified = None
_phase = 'startup'


def check(ok):
    if not ok:
        raise RuntimeError('training guard stopped')


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def preflight(pin):
    """Call once at startup, before preparing the tape or allocating a model."""
    global _verified
    _verified = None
    begin, stamp = now(), utc()
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    check(len(pin) == 40 and all(c in '0123456789abcdef' for c in pin))
    check(Path.cwd() == ROOT)
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
                                     stderr=subprocess.DEVNULL, timeout=10)
    check(actual.strip() == pin)
    _verified = pin, begin, stamp


def stage(name):
    """Closed vocabulary. Never present caller-provided text as a diagnostic."""
    global _phase
    check(name in ('startup', 'inputs', 'sizing', 'restore', 'train', 'publish',
                   'score', 'save', 'verify', 'query'))
    _phase = name


def _location(error):
    # Pick the last worker line, omitting generic check() and external frames.
    line = 0
    tb = error.__traceback__
    while tb is not None:
        code = tb.tb_frame.f_code
        if Path(code.co_filename).parent == Path(__file__).parent and code is not check.__code__:
            line = tb.tb_lineno
        tb = tb.tb_next
    return line


def safe(main, *, diagnostic=False):
    """Do not forward a traceback, a subprocess command or a private pathname."""
    try:
        return main()
    except (Exception, KeyboardInterrupt) as error:
        if diagnostic:
            kind = type(error).__name__
            if not (kind.isascii() and kind.isidentifier() and len(kind) <= 64):
                kind = 'Exception'
            print(f'stage={_phase} exception={kind} line={_location(error)}', file=sys.stderr)
        print('Training stopped. Preserve the last verified checkpoint. No retry.',
              file=sys.stderr)
        return 1


def _ordinary(path):
    check(not path.is_symlink() and not any(p.is_symlink() for p in path.parents))
    check(stat.S_ISREG(path.stat().st_mode))
    return path.stat().st_size


def _slot_limit(slot):
    if slot is None:
        return SLOT
    check(type(slot) is int and slot in (SLOT, LARGE_SLOT))
    return slot


def _digest(path, *, slot=None):
    check(0 < _ordinary(path) <= _slot_limit(slot))
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def _driver_bytes():
    """Optional process accounting. Some WSL drivers expose no per-PID data."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
             '--format=csv,noheader,nounits'], check=True, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=2, text=True)
        samples = []
        for line in result.stdout.splitlines():
            pid, sep, used = line.partition(',')
            if sep and pid.strip() == str(os.getpid()):
                samples.append(int(used.strip()))
        return sum(samples) * MIB if samples else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class _Writer:
    """Sequential file for torch.save. Reject excess bytes before writing."""
    def __init__(self, file, slot=None):
        self.file = file
        self.limit = _slot_limit(slot)

    def tell(self):
        return self.file.tell()

    def write(self, data):
        size = memoryview(data).nbytes
        check(size <= self.limit - self.tell())
        actual = self.file.write(data)
        check(actual == size)
        return actual

    def flush(self):
        self.file.flush()


class Guard:
    def __init__(self, out, pin, existing_bytes, digest, *, continuation=False,
                 gpu=False, inputs=(), preserve=None, slot=None, disk=None):
        check(_verified and _verified[0] == pin)
        _, self.begin, self.start_utc = _verified
        self.mark = self.begin
        self.out = Path(out).absolute()
        self.resume = continuation
        self.existing = existing_bytes
        self.gpu = bool(gpu)
        self.slot = _slot_limit(slot)
        self.disk = DISK175 if self.slot == LARGE_SLOT else DISK
        if disk is not None and disk != self.disk:
            check(self.slot == LARGE_SLOT and (
                (disk == DISK176 and self.out.name == '176-paired') or
                (disk == DISK183 and self.out == RUNS/'183-paired' and not continuation)))
            self.disk = disk
        self.allocator = ALLOC175 if self.slot == LARGE_SLOT else 4*GIB
        self.identity = dict(pin=pin, tape=digest, gpu=self.gpu)
        if self.slot == LARGE_SLOT:
            self.identity['slot_bytes'] = self.slot
        if self.disk in (DISK176, DISK183):
            self.identity['disk_bytes'] = self.disk
        self.inputs = {Path(file) for file in inputs}
        self.preserve = dict(preserve or {})
        self.inputs.update(self.preserve)
        self.peaks = dict(host_bytes=0, gpu_bytes=0, driver_bytes=0, combined_bytes=0,
                          driver_samples=0)
        self.cursor = {}
        self._committed = {}
        self.path = None
        self.generation = self.offset = 0
        self.previous_digest = None
        self.status = 'new'
        self.lock = None
        self._mutex = threading.Lock()
        self._stop = threading.Event()
        self.thread = None

    @property
    def elapsed(self):
        return (self.offset + now() - self.begin) // NS

    @property
    def since_save(self):
        return (now() - self.mark) // NS

    @property
    def remaining(self):
        return max(0, WALL - self.elapsed)

    def _arm(self):
        # The OS clock also stops a hung native kernel or a blocked interpreter.
        left = min(self.begin + WALL*NS - self.offset, self.mark + CHUNK*NS) - now()
        check(left > 0)
        signal.setitimer(signal.ITIMER_REAL, left / NS)

    def _measure(self, reserved=0, driver=None):
        check(0 <= reserved <= self.allocator and (self.gpu or not reserved))
        host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        with self._mutex:
            p = self.peaks
            p['host_bytes'] = max(p['host_bytes'], host)
            p['gpu_bytes'] = max(p['gpu_bytes'], reserved)
            if driver is not None:
                p['driver_samples'] += 1
                p['driver_bytes'] = max(p['driver_bytes'], driver)
            large = self.slot == LARGE_SLOT
            # Charge the whole device allowance when 175 lacks telemetry.
            floor = GPU175 if large and not p['driver_samples'] else self.allocator
            device = max(p['driver_bytes'], floor if self.gpu else 0)
            p['combined_bytes'] = max(p['combined_bytes'], p['host_bytes'] + device)
            if large:
                check(p['host_bytes'] <= HOST175 and device <= GPU175
                      and p['combined_bytes'] <= 36*GIB)
            else:
                check(p['host_bytes'] <= 5*GIB and p['combined_bytes'] <= 10*GIB)
        check(self.elapsed < WALL and self.since_save < CHUNK)

    def check(self, gpu_bytes=0):
        """Call regularly with torch.cuda.max_memory_reserved() on CUDA."""
        self._measure(reserved=int(gpu_bytes))

    def _watch(self):
        tick = 0
        try:
            while not self._stop.wait(0.5):
                self._measure(driver=_driver_bytes() if self.gpu and tick % 8 == 0 else None)
                tick += 1
        except BaseException:
            # A blocked training thread cannot be trusted to handle an
            # exception. The previous durable cursor remains non-resumable.
            os.write(2, b'Training guard stopped the worker. No retry.\n')
            os._exit(1)

    def _record(self, status, generation, digest, cursor):
        tmp = self.out / 'writing.json'
        state = dict(status=status, generation=generation, digest=digest, cursor=cursor,
                     identity=self.identity, elapsed_ns=self.offset + now() - self.begin,
                     started_utc=self.start_utc, updated_utc=utc(), peaks=dict(self.peaks))
        data = json.dumps(state, sort_keys=True, allow_nan=False).encode()
        check(len(data) <= MIB)
        with tmp.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.out / 'current.json')
        fd = os.open(self.out, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _slot(self, generation):
        return self.out / f'model-{generation:06d}.pt'

    def _check_preserved(self):
        for path, digest in self.preserve.items():
            check(self.out not in path.absolute().parents and _digest(path, slot=self.slot) == digest)

    def __enter__(self):
        check(self.status == 'new' and not self.out.is_symlink() and
              not any(p.is_symlink() for p in self.out.parents) and '..' not in self.out.parts)
        protected = ('170', '171', '172')
        if self.slot == LARGE_SLOT:
            protected += ('173', '174')
        check(RUNS in self.out.parents and
              not self.out.relative_to(RUNS).parts[0].startswith(protected))
        check(sum(_ordinary(p) for p in self.inputs) <= self.existing and
              self.existing + 2*self.slot + RESERVE < self.disk)
        check(not signal.getitimer(signal.ITIMER_REAL)[0])
        self.old_alarm = signal.signal(signal.SIGALRM, signal.SIG_DFL)
        try:
            self._arm()
            self._check_preserved()
            if not self.resume:
                self.out.mkdir(mode=0o700, exist_ok=False)
            else:
                _ordinary(self.out / 'lock')
            check(self.out.stat().st_mode & 0o077 == 0)
            self.lock = (self.out / 'lock').open('rb' if self.resume else 'xb')
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.resume:
                current = self.out / 'current.json'
                check(_ordinary(current) <= MIB)
                state = json.loads(current.read_bytes())
                check(state['status'] == 'paused' and state['identity'] == self.identity)
                self.generation = state['generation']
                self.offset = state['elapsed_ns']
                check(0 < self.generation and 0 < self.offset < WALL*NS)
                self._arm()
                self.path = self._slot(self.generation)
                check(_digest(self.path, slot=self.slot) == state['digest'])
                self.previous_digest = state['digest']
                self.cursor = state['cursor']
                self._committed = json.loads(json.dumps(self.cursor))
                self.start_utc = state['started_utc']
                self.peaks = state['peaks']
            self.check()
            self._record('running', self.generation, self.previous_digest, self.cursor)
            self.status = 'running'
            self.thread = threading.Thread(target=self._watch, daemon=True)
            self.thread.start()
            return self
        except BaseException:
            self._close()
            raise

    def _close(self):
        self._stop.set()
        if self.thread and self.thread.is_alive():
            self.thread.join()
        if self.lock is not None:
            self.lock.close()
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self.old_alarm)

    def __exit__(self, kind, value, traceback):
        try:
            if kind is not None or self.status == 'running':
                self._record('failed', self.generation, self.previous_digest, self._committed)
                check(kind is not None)
        finally:
            self._close()

    def load(self, reader):
        check(self.path is not None and _digest(self.path, slot=self.slot) == self.previous_digest)
        with self.path.open('rb') as f:
            result = reader(f)
        check(result is not None and result is not False)
        self.check()
        return result

    def save(self, writer, reader, cursor, status='running'):
        """Read back a complete new model before committing or rotating files."""
        check(self.status == 'running' and isinstance(cursor, dict) and
              status in ('running', 'paused', 'complete', 'time_stop'))
        self.check()
        check(shutil.disk_usage(self.out).free > self.slot + RESERVE)
        check(self.existing + sum(_ordinary(p) for p in self.out.iterdir()) +
              self.slot + RESERVE < self.disk)
        generation = self.generation + 1
        fresh = self._slot(generation)
        with fresh.open('xb') as f:
            writer(_Writer(f, self.slot))
            f.flush()
            os.fsync(f.fileno())
        digest = _digest(fresh, slot=self.slot)
        with fresh.open('rb') as f:
            result = reader(f)
        check(result is not None and result is not False)
        del result
        self._check_preserved()
        self.check()
        self._record(status, generation, digest, cursor)
        old = self.path
        self.path, self.previous_digest, self.generation = fresh, digest, generation
        self.status = status
        self.cursor = json.loads(json.dumps(cursor))
        self._committed = json.loads(json.dumps(cursor))
        self.mark = now()
        self._arm()
        if old is not None:
            old.unlink()
        return fresh
