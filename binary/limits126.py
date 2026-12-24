"""One local 4090 job, including preflight and any explicitly requested resume."""
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import time

import numpy as np


OUT = Path('runs/126-inquiry')
LIMIT = 34_200
GPU = 17 * 2**30
HOST = 12 * 2**30
MAX_FILE = 3_840_000_000
MAX_JSON = 384 * 1024


def device():
    import torch
    cuda = torch.cuda
    if (not cuda.is_available() or cuda.get_device_name(0) != 'NVIDIA GeForce RTX 4090'
            or not cuda.is_bf16_supported()):
        raise RuntimeError('Expected RTX 4090 with bf16')
    free, total = cuda.mem_get_info(0)
    if free < 19 * 2**30:
        raise MemoryError('Insufficient free VRAM')
    cuda.set_per_process_memory_fraction(GPU / total, device=0)
    return dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                cuda=str(torch.version.cuda), gpu=cuda.get_device_name(0))


def clock(out, commit, resume):
    """Return original start and hard watchdog seconds, allowing 25 s for shutdown."""
    if (out != OUT or out.is_symlink() or out.parent.is_symlink()
            or not re.fullmatch('[a-f0-9]{40}', commit)):
        raise ValueError('Expected local run directory and pinned commit')
    now = time.time()
    start = int(os.environ.get('INQUIRY126_START', int(now)))
    if resume:
        if (any(p.is_symlink() or not p.is_file() for p in out.iterdir())
                or not (out/'checkpoint.pt').is_file() or (out/'summary.json').exists()):
            raise ValueError('Not an interrupted run')
        record = json.loads((out/'run.json').read_bytes())
        if record['commit'] != commit:
            raise ValueError('Different code commit')
        start = record['start']
    elif out.exists():
        raise FileExistsError('Output already exists')
    if type(start) is not int or not 0 <= now-start < LIMIT-180:
        raise TimeoutError('Outside original time budget')
    return start, int(LIMIT-(now-start))-25


def _json(dest, record):
    data = json.dumps(record, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()+b'\n'
    if len(data) > MAX_JSON:
        raise ValueError('Record too large')
    tmp = dest.with_suffix('.json.tmp')
    tmp.write_bytes(data)
    tmp.replace(dest)


def _disk(out):
    # Reserve enough space to replace even a maximal checkpoint without unlinking it first.
    size = sum(p.stat().st_size for p in out.iterdir())
    if size + MAX_FILE + 2**20 >= 20_000_000_000 or shutil.disk_usage(out).free <= MAX_FILE + 2**20:
        raise OSError('Disk guard')
    return size


class Run:
    def __init__(self, out, commit, resume=False):
        self.out, self.commit, self.resume = Path(out), commit, resume
        self.stage = 'preflight'
        self.done = False
        self.previous = {}

    def __enter__(self):
        self.start, _ = clock(self.out, self.commit, self.resume)
        self.last_save = time.monotonic()
        self.end = self.last_save + LIMIT - (time.time()-self.start)
        self.versions = device()
        self.out.mkdir(parents=True, exist_ok=self.resume)
        identity = dict(commit=self.commit, start=self.start, versions=self.versions)
        if self.resume:
            self.previous = json.loads((self.out/'partial.json').read_bytes())['resources']
            if json.loads((self.out/'run.json').read_bytes()) != identity:
                raise ValueError('Resume environment changed')
        else:
            _json(self.out/'run.json', identity)
            self.partial({})
        _disk(self.out)
        self.check()
        return self

    def remaining(self):
        return min(self.end-time.monotonic(), self.start+LIMIT-time.time()) - 180

    def check(self):
        import torch
        if self.remaining() <= 0 or time.monotonic()-self.last_save > 25*60:
            raise TimeoutError('Wall time or checkpoint deadline')
        if (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 >= HOST
                or torch.cuda.max_memory_reserved(0) > GPU):
            raise MemoryError('Training memory guard')

    def stats(self):
        import torch
        peaks = dict(host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                     cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(0),
                     cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(0))
        for key in peaks:
            peaks[key] = max(peaks[key], self.previous.get(key, 0))
        return dict(versions=self.versions, resumed=self.resume, elapsed_s=time.time()-self.start,
                    **peaks, output_bytes=sum(p.stat().st_size for p in self.out.iterdir()))

    def due(self):
        return time.monotonic()-self.last_save >= 15*60

    def _store(self, name, data):
        import torch
        self.check()
        _disk(self.out)
        tmp = self.out/'pending.pt'
        with tmp.open('wb') as f:
            torch.save(data, f)
            f.flush()
            os.fsync(f.fileno())
        size = tmp.stat().st_size
        if not 0 < size <= MAX_FILE:
            raise ValueError('Invalid save size')
        tmp.replace(self.out/name)
        return size

    def save(self, state_dict):
        size = self._store('checkpoint.pt', dict(commit=self.commit, start=self.start, state=state_dict))
        self.last_save = time.monotonic()
        return size

    def load(self):
        import torch
        if not self.resume:
            raise ValueError('Only load on explicit resume')
        record = torch.load(self.out/'checkpoint.pt', map_location='cpu', weights_only=True)
        if record['commit'] != self.commit or record['start'] != self.start:
            raise ValueError('Checkpoint belongs to a different run')
        return record['state']

    def export(self, name, state_dict):
        if name not in ('small.pt', 'transformer.pt', 'large.pt'):
            raise ValueError('Unexpected model name')
        return self._store(name, state_dict)

    def _record(self, name, payload, status):
        _json(self.out/name, dict(payload, resources=self.stats(), stage=self.stage,
                                  commit=self.commit, status=status))

    def partial(self, payload):
        self._record('partial.json', payload, 'running')

    def finish(self, payload):
        self.check()
        if self.done:
            raise ValueError('Already finished')
        self._record('partial.json', payload, 'complete')
        self._record('summary.json', payload, 'complete')
        self.done = True

    def __exit__(self, exc_type, exc, tb):
        if not self.done:
            old = json.loads((self.out/'partial.json').read_bytes())
            old['stop_reason'] = exc_type.__name__ if exc_type else 'incomplete'
            self._record('partial.json', old, 'stopped')
