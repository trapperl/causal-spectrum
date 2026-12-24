"""Optional native execution of 119's mean-field calculation for experiment 120."""
import ctypes
from functools import lru_cache
from hashlib import sha256
import operator
import os
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import scope_flow


SOURCE = Path(__file__).with_name('flow120.c')
CODE = SOURCE.read_bytes()
DIGEST = sha256(CODE).hexdigest()


@lru_cache(maxsize=1)
def _backend():
    """Compile our local source once. NumPy remains the portable reference."""
    compiler = shutil.which('gcc')
    if not compiler or platform.system() != 'Linux':
        return None
    flags = ['-std=c11', '-O3', '-march=native', '-fno-fast-math', '-ffp-contract=off',
             '-fPIC', '-shared']
    if platform.machine() == 'x86_64':
        flags += ['-mprefer-vector-width=512']
    try:
        with TemporaryDirectory(prefix='flow120-') as tmp:
            path = str(Path(tmp).resolve()/'flow.so')
            subprocess.run([compiler, *flags, '-x', 'c', '-', '-o', path],
                           input=CODE, capture_output=True, check=True, timeout=20,
                           env=dict(os.environ, TMPDIR=str(Path(tmp).resolve())))
            fn = ctypes.CDLL(path).project
    except (OSError, subprocess.SubprocessError):
        return None
    ints = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    doubles = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    fn.argtypes = [ctypes.c_size_t]*3 + [ints, doubles, doubles, doubles]
    fn.restype = None
    return fn


class Flow(scope_flow.Flow):
    """Use native code on the two-command, at-most-three-sender domain."""

    def __init__(self, routes, start):
        n = start.size
        routes = np.asarray(routes, dtype=np.intp)
        if routes.shape != (2, n) or not n or routes.min() < 0 or routes.max() >= n:
            raise ValueError('Expected two in-range destination tables')
        super().__init__(routes, start)
        self.kernel = _backend() if max(map(len, self.rivals)) <= 2 else None
        if self.kernel is not None:
            packed = np.full((2, n, 3), n, dtype=np.int32)
            packed[:, :, 0] = routes
            for b, rivals in enumerate(self.rivals):
                for j, (active, other) in enumerate(rivals, 1):
                    packed[b, active, j] = other
            packed.setflags(write=False)
            self._packed = packed

    def project(self, boards, remaining):
        steps = operator.index(remaining)
        if self.kernel is None or steps <= 0:
            return super().project(boards, steps)
        n = self.free.size
        mass = np.ascontiguousarray(boards.reshape(-1, n) == 1, dtype=np.float64)
        scratch = np.empty((3, n+1, 8), dtype=np.float64)
        self.kernel(n, len(mass), steps, self._packed, self.free, mass, scratch)
        return mass.reshape(boards.shape)
