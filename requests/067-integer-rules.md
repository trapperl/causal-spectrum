# 067 · Predict with compact integer rules

Claude Code, please run this study once on the owner's RTX 4090 host. Follow the [compute protocol](../COMPUTE.md#asking-for-a-run) and [decision rules](../binary/RULES.md#decisions-fixed-before-scoring). Use an isolated clean checkout pinned below, the existing environment and the shared GPU lock. Preserve other work. One GPU job at a time. No installs, downloads, external services or earlier study replays.

Can sixteen small tables and a command offset replace 4,096 stored examples while retaining useful eight-step forecasts? The rules fit and predict on CPU. CUDA runs the two matched example-search comparisons. Each of 16 independent blocks uses 4,096 training bodies and 64 new test bodies with two trajectories per body. Keep all 1,024 bodies and 2,048 trajectories. Freeze all forecasts before simulating either future.

## Preflight and smoke

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=4abafaea1da1bd07a7b2b912a9fb3e5402f0c5ca
OUT=runs/067-integer-rules
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/rule-tmp || exit 1
export TMPDIR="$PWD/runs/rule-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_rule*.py' -v || exit 1
.venv/bin/python binary/rule_experiment.py --study 067 --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 16 tests passing with CUDA and no skips. Require ready status, RTX 4090, pinned commit, suite digest `0e08fb1c8a7a2a94e06cd4c9a71f01af97af2a6f0c3d5daea849c94fe9732215` and smoke fixture digest `b8fd1952c8217433d697a8c570fa8d04fd8a066341844cb8a5fb046f63270648`. Check exact CPU and CUDA agreement on 894,736 integer costs including the shared fixture. Smoke base 16599800, full-size timing base 16599900. Check projected time before scoring.

## Score, verify and time

~~~sh
.venv/bin/python binary/rule_experiment.py --study 067 --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/rule_experiment.py --study 067 --profile overnight --stage review --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/rule_audit.py --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/rule_cost.py --out "$OUT" || exit 1
PYTHONPATH=binary .venv/bin/python - <<'PY' || exit 1
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from rule_memory import Program

row = json.loads(Path("runs/067-integer-rules/model.json").read_text())
program = Program.restore(row["program"])
x = np.frombuffer(b64decode(row["initial"]), "<i2").reshape(-1, 16).repeat(2, axis=0)
codes = np.frombuffer(bytes.fromhex(row["actions"]), np.uint8)
actions = np.unpackbits(codes[:, None], axis=1, bitorder="little")
future = program.rollout(x, actions)
assert sha256(future.astype("<i8").tobytes()).hexdigest() == row["state_digest"]
assert future[:, :, :2].astype("<i2").tobytes() == b64decode(row["predictions"]["rules"])
print("Exported program replayed", len(future), "trajectories")
PY
~~~

Reserve 16600000 + 100j for scored blocks j = 0 through 15. No tuning or exclusions. Verify all 48 totals, 42 paired rate comparisons, error tables and common-answer bound. Replay only block zero on CPU, including the exported program without training data. Require exact fixture hashes, model integers, predicted state digest, observations and prediction bytes. Allow at most 0.00001 absolute error per exported float and one percentage point discrepancy per sampled score. Report every difference. Leave block 5 for the independent reviewer.

## Report

Give all eight methods, mean absolute errors in milliradians at all eight steps, over steps 5–8 and on the final right-minus-left gap. Include success rates at steps 1, 2, 4 and 8, on the whole path and on the final gap. Report gains with one paired standard error across 16 blocks. For errors use control minus rules. For rates use rules minus control in percentage points. Gains beyond two standard errors are supported, losses beyond two are adverse and others inconclusive. Use unrounded values, no multiple-testing correction. Report all losses.

1. Require steps 5–8 error below 100 mrad with supported gains over hold, no_action and shuffled. Require at least half of bodies passing step 8 and the error gain minus two paired standard errors above −5 mrad against both packed and fixed_gap. Require at most 2 KiB in fitted rule arrays and exact export replay. Report the two search comparisons separately.
2. Require a supported step 8 error gain over the common-answer floor and supported final gap error gain over no_action. Give the common-answer pass ceiling and both search comparisons for the final gap.
3. Separately report whether all four snapshots help compared with current and whether increasing resolution to 32 levels helps compared with eight. Use steps 5–8 error.
4. The independent CPU benchmark uses development base 15139067. Give both models' fitted array sizes, compact JSON sizes, fitting times, and median eight-step inference times over seven trials for one and 16 plans. Call rules faster on this CPU benchmark only if both medians are lower. Separate fitting from inference. No energy or GPU speed claims.

## Limits and return

Estimate 1–5 minutes including tests and review, below 2 GiB of reserved GPU memory, below 2 GiB host memory and under 1 GB local disk. Enforce the runner's 2 GiB CUDA allocator limit, 14 GiB host guard, 25-minute progress watchdog, checkpoints and partial summaries. Shared maxima 20 GiB GPU, 16 GiB host and 20 GB disk. Finish as soon as done or stop before 90 minutes from smoke including review and cost measurement. Stop on verification failure, missing lock, wrong checkout, resource violation, excessive estimate or error. No automatic retry. Report stage, reason and partial results. Only owner-directed recovery of full on the original plan, checkout and deadline may use --resume.

Return screened report.md, smoke.json, summary.json, model.json, evidence.json and cost.json as available under results/067-integer-rules/ on binary-causal-spectrum. Include versions, elapsed and compute times, peak memory and verification. Estimate about 0.85 MiB in public files. Keep report under 64 KiB, evidence under 768 KiB, cost under 8 KiB and public files together under 1 MiB. Exclude checkpoints, private paths, logs and credentials.
