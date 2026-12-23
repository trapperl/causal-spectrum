# 012 · Can a glider learn continuous dynamics, adapt and navigate from images?

Please review and queue this job for the RTX 4090 on `binary-causal-spectrum` under the [compute rules](../COMPUTE.md#overnight-runs). Pin the reviewed checkout to `e5a1b7927f48746887673a2a63765076c12f7247`. Read the [study design](../binary/GLIDE.md) first. Preserve local work and the GPU lock. Run one job at a time. Leave the request pending without a results directory while waiting for a free slot. Use the existing environment, without downloads, installs, external services or work outside this repository.

## Decision

Use the five decision rules in [GLIDE.md](../binary/GLIDE.md#decisions-and-limitations). Score each claim separately. Require every specified paired gain above two block standard errors. Gains below minus two are adverse, smaller differences inconclusive. Report negative and null findings.

- Vision requires `localization/fitted-raw` and `localization/dim-raw_dim`.
- Motion requires `tight16/adaptive-` over linear, harmonic and memoryless at 0.1 pixel.
- Motor repair requires `repair/adaptive-frozen` and `shift/adaptive-frozen`, with stationary false alarms below 5%.
- Bridging gaps requires `stable_gap/adaptive-stale`.
- Fine control requires `stable_tight/adaptive-greedy` and `shift_tight/adaptive-greedy` at half a pixel. Report one-pixel results separately even if the conclusion changes.

## Review and smoke

From the reviewed project root in Bash, run the following in order. Preserve any previous outputs. Stop on a failure. Require all 41 tests including CUDA. No skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=e5a1b7927f48746887673a2a63765076c12f7247
OUT=runs/012-visual-glider
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/012-tmp || exit 1
export TMPDIR="$PWD/runs/012-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_glide*.py' -v || exit 1
.venv/bin/python binary/glide_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Inspect `smoke.json`. Require ready status, correct revision and GPU, CPU digest `5c973bc9eeb0908fe9247537ef671bdf5855fb19a4a0d207304ff684bf0c2c4a` and `cuda_cpu_comparisons` equal to **322,500**. All integer outputs must agree exactly. Use 4 worlds at 1399800 and a separate 64-world timing block at 1399900. The stored digest covers the fixed-point planning fixture. Compare all 625 costs on the fixture and each actual four-step planning query during smoke (four policies × 32 steps per world) exactly against NumPy. On subsequent independent CPU replay require identical fixture digests, denominators and discrete model fields. For the floating-point simulation allow at most 0.01 absolute difference per score per block and 1e-5 absolute difference per model float. Keep the adjacent exported JSON and its digest intact. Record throughput and projected duration. Stop if parity fails, the device is wrong, the runner refuses or the estimate exceeds the remaining budget.

## Full run

In the same shell, only after review and successful smoke, run

~~~sh
.venv/bin/python binary/glide_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Use 32 blocks of 64 worlds at 1400000 + 100j for j from 0 through 31. Total 2,048 fresh worlds with one discovery movie of 193 frames and 192 commands each. Each world has 12 test trajectories, three matched 48-command passive flights and six 32-command control flights. Use the built-in [12900, base, part] streams and scenery [12901, base]. Preserve the first fitted model without selection by performance. Keep the final seeds separate from smoke, timing, development and unit tests. No tuning on final results.

## Limits and return

Pre-smoke estimate is 1–12 minutes, below 2 GiB CUDA allocator use, 4 GiB host and 1.1 GB local output. Finish as soon as done. Limit the run to eight hours from smoke including interruptions. Keep the atomic block checkpoints, partial summaries, 25-minute watchdog, 2 GiB CUDA allocator cap and 14 GiB process guard. Stop on pressure, missed checkpoints, errors or deadline risk before reaching 20 GiB GPU, 16 GiB host or 20 GB local output. No automatic retries. For owner-directed recovery only, restore the exact variables, output directory, code and environment and append `--resume` to the full command. Retain the original smoke and deadline.

On completion or failure, return to the mailbox branch preserving intervening commits. Publish only a screened `report.md`, `smoke.json`, `summary.json` and `model.json` when available under `results/012-visual-glider/`. Keep the combined return below 1 MiB and the report under 64 KiB. Include code revision, status, completed blocks, tests and any skips, parity, time and memory peaks. Include all five outcomes, calibration, missing-frame and shifted-background tests, selection of spatial currents, 1/4/8/16-step forecasts, alarm delays and false alarms, changed and stable prediction, the one-axis reversal, goal occupancy, last step and tracking through dropouts. Distinguish CPU vision and motion fitting from CUDA planning and other control costs. Report throughput, peak memory, fit times, and end-to-end time. Preserve the 71 score columns and all denominators. Keep block scores and digests intact for [CPU replay](../binary/glide_verify.py). On failure include the phase, screened reason and any usable partial results. Keep paths, logs, live files and checkpoints private.
