"""132. One bounded five-decoder run with the original 126 resource guards."""
import json
import os
from pathlib import Path
import re
import time

import limits126 as base
from limits129 import device


OUT = Path('runs/132-cross')
LIMIT, GPU, HOST = base.LIMIT, base.GPU, base.HOST
MAX_FILE, MAX_JSON = base.MAX_FILE, base.MAX_JSON
EXPORTS = tuple(f'm{i}.pt' for i in range(1, 6))


def clock(out, commit, resume):
    """Include preflight and any downtime. Reserve 25 seconds for shell shutdown."""
    if (out != OUT or out.parent.is_symlink() or out.is_symlink()
            or not re.fullmatch('[0-9a-f]{40}', commit)):
        raise ValueError('Expected the pinned 132 checkout and local output directory')
    now = time.time()
    if resume:
        required = ('run.json', 'partial.json', 'checkpoint.pt')
        if (not out.is_dir() or (out/'summary.json').exists()
                or not all((out/name).is_file() for name in required)
                or any(p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1
                       for p in out.iterdir())):
            raise ValueError('Expected a local interrupted 132 run with a checkpoint')
        identity = json.loads((out/'run.json').read_bytes())
        progress = json.loads((out/'partial.json').read_bytes())
        if (identity['commit'] != commit or progress['commit'] != commit
                or progress['status'] not in ('running', 'stopped')):
            raise ValueError('Changed run identity or completed run')
        start = identity['start']
    else:
        if out.exists():
            raise FileExistsError('Refusing to replace an existing 132 run')
        start = int(os.environ.get('CROSS132_START', int(now)))
    if type(start) is not int or not 0 <= now-start < LIMIT-180:
        raise TimeoutError('Outside original 132 time budget')
    return start, int(LIMIT-(now-start))-25


class Run(base.Run):
    """Share atomic checkpoints, restricted CPU reloads and memory/disk/time checks."""
    def __enter__(self):
        self.start, _ = clock(self.out, self.commit, self.resume)
        self.last_save = time.monotonic()
        self.end = self.last_save + LIMIT - (time.time()-self.start)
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
        if name not in EXPORTS:
            raise ValueError('Unexpected 132 decoder export')
        path = self.out/name
        if path.exists() or path.is_symlink():
            raise FileExistsError('Refusing to replace a decoder export')
        return self._store(name, state_dict)
