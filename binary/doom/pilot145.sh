#!/usr/bin/env bash
# Run the pinned Hangar study from the repository root. Keep local data private.
set -euo pipefail
umask 077
if [[ $# != 1 || ! $1 =~ ^[a-f0-9]{40}$ ]]; then
    echo 'Usage: bash binary/doom/pilot145.sh FULL_CODE_COMMIT' >&2
    exit 2
fi
[[ $(git rev-parse HEAD) == "$1" ]] || { echo 'Use the pinned code revision' >&2; exit 2; }
git diff --quiet HEAD -- binary/doom binary/consequence145.py binary/transfer145.py binary/abstraction145.py
[[ -z $(git ls-files --others --exclude-standard -- binary/doom) ]]
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DOOM_WAD="${DOOM_WAD:-${DOOM_IWAD:-$PWD/runs/doom/doom.wad}}"
[[ -r "$DOOM_WAD" && -f "$DOOM_WAD" ]] || {
    echo 'Set DOOM_WAD to the local original Doom IWAD or use runs/doom/doom.wad' >&2
    exit 2
}
[[ ${HANGAR_PLAN:-} == /* && -f "$HANGAR_PLAN" && -r "$HANGAR_PLAN" ]] || {
    echo 'Set HANGAR_PLAN to the absolute path of the local 538-decision second-leg champion best.json' >&2
    exit 2
}
mkdir -p runs
exec 9>>runs/145-hangar.lock
flock -n 9 || { echo 'Another 145 pilot is running' >&2; exit 2; }
[[ ! -e runs/145-hangar && ! -L runs/145-hangar && ! -e results/145-hangar ]] || {
    echo 'Existing pilot detected. Keep its data and review its summary.' >&2
    exit 2
}
export TMPDIR="$PWD/runs"
py="${HANGAR_PYTHON:-.venv/bin/python}"
export DOOM_IWAD="$DOOM_WAD"
ulimit -v 12582912
"$py" - <<'PY'
import os
import shutil
import sys
import unittest
from importlib.metadata import version
from binary.doom.record import identify

if sys.version_info[:2] != (3, 12):
    raise SystemExit("Use Python 3.12 for the pinned pilot")
for package, wanted in [("numpy", "2.3.5"), ("vizdoom", "1.3.3")]:
    if version(package) != wanted:
        raise SystemExit(f"Expected {package}=={wanted}")
if shutil.disk_usage("runs").free < 3 * 1024**3:
    raise SystemExit("Need at least 3 GiB free under runs")
name, _ = identify(os.environ["DOOM_WAD"])
if not name:
    raise SystemExit("Pilot requires a verified Doom release from record.CAMPAIGN")
print("Identified", name)
suite = unittest.defaultTestLoader.discover("binary/doom", top_level_dir=".")
result = unittest.TextTestRunner(verbosity=1).run(suite)
if not result.wasSuccessful() or result.skipped or result.testsRun < 213:
    raise SystemExit("Incomplete tests")
PY
exec "$py" -m binary.doom.study145 --iwad "$DOOM_WAD" --plan "$HANGAR_PLAN" \
    --out runs/145-hangar --workers 22 --seconds 1550
