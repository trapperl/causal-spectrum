#!/usr/bin/env bash
# The reviewer holds the shared GPU lock. Also lock this run locally.
set -euo pipefail
export RANK129_START
RANK129_START=$(date +%s)
[[ $# == 1 || ( $# == 2 && $2 == --resume ) ]] || {
    echo "Usage: bash binary/rank129_job.sh COMMIT [--resume]" >&2
    exit 2
}
[[ $1 =~ ^[0-9a-f]{40}$ && "$(git rev-parse HEAD)" == "$1" ]]
git diff --quiet HEAD --
[[ -z "$(git ls-files --others --exclude-standard -- . ':(exclude).venv')" ]]
[[ ! -e results/129-rank && ! -L runs && ! -L runs/129-rank.lock ]]
mkdir -p runs
exec 9>>runs/129-rank.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_DISABLE=1 PYTHONPATH=binary TMPDIR="$PWD/runs"
ulimit -f 3750000
seconds=$(.venv/bin/python - "$@" <<'CLOCK'
import sys
from limits129 import OUT, clock
print(clock(OUT, sys.argv[1], len(sys.argv) == 3)[1])
CLOCK
)
# Bound tests and training together. Explicit continuation uses the old start.
exec timeout --kill-after=20s "${seconds}s" .venv/bin/python - "$@" <<'CHECK'
import os
import sys
import unittest

from limits129 import OUT, TESTS, device
device()
suite = unittest.TestLoader().discover('binary', pattern='test_*129.py')
result = unittest.TextTestRunner(verbosity=2).run(suite)
if TESTS <= 0 or result.testsRun != TESTS or result.skipped or not result.wasSuccessful():
    raise SystemExit('Missing, skipped or failed 129 tests')
os.execv(sys.executable, [sys.executable, 'binary/train129.py',
                         '--out', str(OUT), '--commit', *sys.argv[1:]])
CHECK
