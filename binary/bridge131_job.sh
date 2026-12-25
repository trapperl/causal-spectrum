#!/usr/bin/env bash
# Hold the shared GPU lock for the job. This lock also prevents a local duplicate.
set -euo pipefail
start=$(date +%s)
[[ $# == 1 && $1 =~ ^[0-9a-f]{40}$ && "$(git rev-parse HEAD)" == "$1" ]]
git diff --quiet HEAD --
[[ -z "$(git ls-files --others --exclude-standard -- . ':(exclude).venv')" ]]
[[ ! -e results/131-bridge && ! -L runs && ! -L runs/131-bridge.lock ]]
[[ -d runs/131-input && ! -L runs/131-input && ! -e runs/131-bridge && ! -L runs/131-bridge ]]
exec 9>>runs/131-bridge.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_DISABLE=1 PYTHONPATH="$PWD/binary" TMPDIR="$PWD/runs"
ulimit -f 8192
exec timeout --kill-after=15s 1650s .venv/bin/python - "$1" "$start" <<'CHECK'
from contextlib import chdir
import os
import sys
import unittest

import run131 as job

job.limits.device()
total = 0
for study in (129, 130, 131):
    suite = unittest.TestLoader().discover('binary', pattern=f'test_*{study}.py')
    # 130 creates a temporary test model in the working directory.
    with chdir('runs' if study == 130 else '.'):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.skipped or not result.wasSuccessful():
        raise SystemExit('Skipped or failed tests')
    total += result.testsRun
if total != job.TESTS:
    raise SystemExit('Unexpected test count')
os.execv(sys.executable, [sys.executable, 'binary/run131.py', '--out', str(job.OUT),
                         '--commit', sys.argv[1], '--start', sys.argv[2], '--tests', str(total)])
CHECK
