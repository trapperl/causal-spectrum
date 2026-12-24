"""129. Keep the 126 checkpoint, disk, memory and time guards for this run."""
import json
import os
from pathlib import Path
import re
import time

import numpy as np

import limits126 as base


TESTS = 43
OUT = Path('runs/129-rank')
LIMIT, GPU, HOST = base.LIMIT, base.GPU, base.HOST
MAX_FILE, MAX_JSON = base.MAX_FILE, base.MAX_JSON


def device():
    if np.__version__ != '2.3.5':
        raise RuntimeError('Expected NumPy 2.3.5')
    return base.device()


def clock(out, commit, resume):
    """Count preflight and downtime against the original 34,200 seconds."""
    if (out != OUT or out.is_symlink() or out.parent.is_symlink()
            or not re.fullmatch('[0-9a-f]{40}', commit)):
        raise ValueError('Expected the 129 local run and pinned code')
    now = time.time()
    start = int(os.environ.get('RANK129_START', int(now)))
    if resume:
        if (not out.is_dir() or any(p.is_symlink() or not p.is_file() for p in out.iterdir())
                or (out/'summary.json').exists()
                or not all((out/p).is_file() for p in ('run.json', 'partial.json', 'checkpoint.pt'))):
            raise ValueError('Expected an interrupted 129 run with a checkpoint')
        identity = json.loads((out/'run.json').read_bytes())
        progress = json.loads((out/'partial.json').read_bytes())
        if (identity['commit'] != commit or progress['commit'] != commit
                or progress['status'] not in ('running', 'stopped')):
            raise ValueError('Run identity or status mismatch')
        start = identity['start']
    elif out.exists():
        raise FileExistsError('Refusing to replace an existing 129 run')
    if type(start) is not int or not 0 <= now-start < LIMIT-180:
        raise TimeoutError('Outside original 129 time budget')
    return start, int(LIMIT-(now-start))-25


class Run(base.Run):
    """Inherit atomic writes, strict CPU reloads, periodic checks and partials."""
    def __enter__(self):
        self.start, _ = clock(self.out, self.commit, self.resume)
        self.last_save = time.monotonic()
        self.end = self.last_save+LIMIT-(time.time()-self.start)
        self.versions = device()
        identity = dict(commit=self.commit, start=self.start, versions=self.versions)
        if self.resume:
            if json.loads((self.out/'run.json').read_bytes()) != identity:
                raise ValueError('Resume environment changed')
            self.previous = json.loads((self.out/'partial.json').read_bytes())['resources']
        else:
            self.out.mkdir(parents=True)
            base._json(self.out/'run.json', identity)
            self.partial({})
        base._disk(self.out)
        self.check()
        return self

    def export(self, name, state_dict):
        if name not in ('decoder.pt', 'ranker.pt'):
            raise ValueError('Unexpected 129 model export')
        return self._store(name, state_dict)
