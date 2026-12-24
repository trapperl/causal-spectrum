#!/usr/bin/env bash
# The reviewer holds the shared GPU lock. A second lock protects this run directory.
set -euo pipefail
export INQUIRY126_START
INQUIRY126_START=$(date +%s)
[[ $# == 1 || ( $# == 2 && $2 == --resume ) ]] || {
    echo "Usage: bash binary/inquiry126_job.sh COMMIT [--resume]" >&2
    exit 2
}
code=$1
[[ $code =~ ^[0-9a-f]{40}$ && "$(git rev-parse HEAD)" == "$code" ]]
git diff --quiet HEAD --
[[ -z "$(git ls-files --others --exclude-standard -- . ':(exclude).venv')" ]]
[[ ! -e results/126-inquiry && ! -L runs && ! -L runs/126-inquiry.lock ]]
mkdir -p runs
exec 9>>runs/126-inquiry.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_DISABLE=1 PYTHONPATH=binary TMPDIR="$PWD/runs"
# Bash uses 1024-byte blocks (512 in POSIX mode). At most four saved .pt files
# and one temporary .pt coexist. No large raw histories or logs.
ulimit -f 3750000
seconds=$(.venv/bin/python - "$@" <<'CLOCK'
import sys
from limits126 import OUT, clock
print(clock(OUT, sys.argv[1], len(sys.argv) == 3)[1])
CLOCK
)
# This watchdog includes preflight. Resume never grants a fresh time budget.
exec timeout --kill-after=20s "${seconds}s" .venv/bin/python - "$@" <<'CHECK'
import os
import sys
import unittest

from limits126 import OUT, device
device()
suite = unittest.TestLoader().discover('binary', pattern='test_*126.py')
result = unittest.TextTestRunner(verbosity=2).run(suite)
if result.testsRun != 22 or result.skipped or not result.wasSuccessful():
    raise SystemExit('Tests absent, skipped or failed')
os.execv(sys.executable, [sys.executable, 'binary/train126.py',
                         '--out', str(OUT), '--commit', *sys.argv[1:]])
CHECK
