#!/usr/bin/env bash
# One job at the code commit named in its request. The caller holds the GPU lock.
set -euo pipefail
[[ $# == 3 ]] || { echo "Usage: bash binary/continual_job.sh STUDY COMMIT SUITE" >&2; exit 2; }
study=$1
code=$2
suite=$3
case "$study" in
    090) name=090-switch-timing ;;
    091) name=091-novelty-detection ;;
    092) name=092-continual-recall ;;
    *) echo "Unknown study" >&2; exit 2 ;;
esac
[[ $code =~ ^[0-9a-f]{40}$ && $suite =~ ^[0-9a-f]{64}$ ]]
[[ "$(git rev-parse HEAD)" == "$code" ]]
git diff --quiet HEAD --
[[ -z "$(git ls-files --others --exclude-standard -- . ':(exclude).venv')" ]]
out=runs/$name
[[ ! -L runs && ! -e $out && ! -L $out ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
export TMPDIR="$PWD/runs/continual-tmp-$study"
mkdir -p runs
mkdir "$TMPDIR"
PYTHONPATH=binary .venv/bin/python - "$suite" <<'CHECK'
import sys
import unittest

import continual_run

if continual_run.suite_hash() != sys.argv[1]:
    raise SystemExit('Unexpected study suite')
continual_run.identity('preflight', 'cuda')
groups = [('shared', 27), ('lag', 27), ('scale', 25), ('next', 28),
          ('frontier', 20), ('expand', 28), ('adapt', 27), ('continual', 29)]
for name, count in groups:
    suite = unittest.TestLoader().discover('binary', pattern='test_'+name+'*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun != count or result.skipped or not result.wasSuccessful():
        raise SystemExit('Test failure, skip or wrong count in '+name)
CHECK
for stage in smoke full review; do
    .venv/bin/python binary/continual_run.py --study "$study" --device cuda \
        --stage "$stage" --commit "$code" --out "$out"
done
