#!/usr/bin/env bash
# The operator holds the shared GPU lock, in addition to this local run lock.
set -euo pipefail
start=$(date +%s)
[[ $# == 1 && $1 =~ ^[0-9a-f]{40}$ && "$(git rev-parse HEAD)" == "$1" ]]
git diff --quiet HEAD --
[[ -z "$(git ls-files --others --exclude-standard -- . ':(exclude).venv')" ]]
[[ ! -e results/128-hybrid && ! -L runs && ! -L runs/128-hybrid.lock ]]
[[ -d runs/128-input && ! -L runs/128-input && ! -e runs/128-hybrid && ! -L runs/128-hybrid ]]
exec 9>>runs/128-hybrid.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_DISABLE=1 PYTHONPATH=binary TMPDIR="$PWD/runs"
ulimit -f 8192
exec timeout --kill-after=15s 1470s .venv/bin/python - "$1" "$start" <<'CHECK'
import os
import sys
import unittest

import limits126
import run128

limits126.device()
suite = unittest.TestSuite(unittest.TestLoader().discover('binary', pattern=p)
                           for p in ('test_*126.py', 'test_*128.py'))
result = unittest.TextTestRunner(verbosity=2).run(suite)
if result.testsRun != run128.TESTS or result.skipped or not result.wasSuccessful():
    raise SystemExit('Missing, skipped or failed tests')
os.execv(sys.executable, [sys.executable, 'binary/run128.py', '--out', str(run128.OUT),
                         '--commit', sys.argv[1], '--start', sys.argv[2],
                         '--tests', str(result.testsRun)])
CHECK
