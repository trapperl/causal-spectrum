#!/usr/bin/env bash
# Keep the shared GPU lock outside this job and a per-checkout lock here.
set -euo pipefail
export CROSS132_START
CROSS132_START=$(date +%s)
[[ $# == 1 || ( $# == 2 && $2 == --resume ) ]] || {
    echo "Usage: bash binary/cross132_job.sh COMMIT [--resume]" >&2
    exit 2
}
[[ $1 =~ ^[0-9a-f]{40}$ && "$(git rev-parse HEAD)" == "$1" ]]
git diff --quiet HEAD --
[[ -z "$(git ls-files --others --exclude-standard -- . ':(exclude).venv')" ]]
[[ ! -e results/132-cross && ! -L runs && ! -L runs/132-cross.lock ]]
mkdir -p runs
exec 9>>runs/132-cross.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_DISABLE=1 PYTHONPATH="$PWD/binary" TMPDIR="$PWD/runs"
ulimit -f 3750000
seconds=$(.venv/bin/python - "$@" <<'CLOCK'
import sys
from limits132 import OUT, clock
print(clock(OUT, sys.argv[1], len(sys.argv) == 3)[1])
CLOCK
)
# Count preflight and any explicitly authorized continuation on the original clock.
exec timeout --kill-after=20s "${seconds}s" .venv/bin/python - "$@" <<'CHECK'
from contextlib import chdir
import os
import sys
import unittest

import train132 as job

job.limits.device()
total = 0
for study in (129, 130, 131, 132):
    suite = unittest.TestLoader().discover('binary', pattern=f'test_*{study}.py')
    with chdir('runs' if study == 130 else '.'):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.skipped or not result.wasSuccessful():
        raise SystemExit('Skipped or failed tests')
    total += result.testsRun
if total != job.TESTS:
    raise SystemExit('Unexpected test count')
os.execv(sys.executable, [sys.executable, 'binary/train132.py', '--out',
                         str(job.limits.OUT), '--commit', *sys.argv[1:]])
CHECK
