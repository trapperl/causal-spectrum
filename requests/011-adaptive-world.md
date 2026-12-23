# 011 · Does adaptive selection improve prediction, hidden-state tracking, planning and a frozen JEPA?

Please review and queue this job for the RTX 4090 on `binary-causal-spectrum` under the [compute rules](../COMPUTE.md#overnight-runs). Pin the reviewed checkout to `f0ef53cc82e4df6e26a02ecf837548011c3790a9`. Read the [study design](../binary/BRIDGE.md) first. Preserve local work and the GPU lock. Run one job at a time. Leave the request pending without a results directory while waiting for a free slot. Use the existing environment, without downloads, installs, external services or work outside this repository.

## Decision

Follow the four decision rules in [BRIDGE.md](../binary/BRIDGE.md#decision-rules). Evaluate the claims separately using the 16 independent retrained blocks. For each claim require every listed paired gain in `paired` above two of its block standard errors. Report negative gains below minus two standard errors as adverse and small differences as inconclusive.

- Exact prediction on new settings requires `reserved/adaptive-` over each of d1k1, d1k4, d2k1, d2k4, d3k1, d3k4 and pooled.
- Hidden-state recovery requires `tracking/filtered-` over current, last_seen and wrong_world.
- Longer planning requires `planning/dp-myopic` and `planning/partial_dp-partial_myopic` on target bits over 16 presses.
- Helping the frozen JEPA head requires `visible/attached-host` and `visible/attached-mismatched`. Always report `visible/attached-bare` separately. Bare uses the same JEPA decoder directly with the world model. Determine whether the extra ridge head costs accuracy.

## Review and smoke

From the reviewed project root in Bash, run the following in order. Preserve any previous outputs. Stop on a failure. Require all 42 bridge tests including CUDA plus all five original JEPA model tests. No skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=f0ef53cc82e4df6e26a02ecf837548011c3790a9
OUT=runs/011-adaptive-world
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/011-tmp || exit 1
export TMPDIR="$PWD/runs/011-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_bridge*.py' -v || exit 1
.venv/bin/python -m unittest jepa.test_model -v || exit 1
.venv/bin/python binary/bridge_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Inspect `smoke.json`. Require ready status, correct revision and GPU, CPU digest `a63ea605951cc07d3de5edba38b8c0be5de065196913b938999add6d11c9253e` and `cuda_cpu_comparisons` equal to **38,400**. All integer outputs must agree exactly. Use 4 worlds with 4 JEPA steps at 1299800 and a separate full-size 64-world 320-step timing block at 1299900. The digest is for the discrete part only. The original JEPA, ridge fits, controller and scoring run on CPU. For independent CPU replay allow at most 1.00 percentage point absolute difference per neural score per block across numerical libraries. All discrete digests, counts and model parameters must match exactly. Record throughput and projected duration. Stop if parity fails, the device is wrong, the runner refuses or the estimate exceeds the remaining budget.

## Full run

In the same shell, only after review and successful smoke, run

~~~sh
.venv/bin/python binary/bridge_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Run 16 blocks of 64 worlds at 1300000 + 100j for j from 0 through 15. Each block trains its own original NumPy spectral JEPA from scratch for 320 steps. Use CUDA for all three Walsh degrees and their forecasts. 1,024 worlds, 15,360 Walsh fits counting four validation folds and one refit per degree, 16 JEPAs and 5,120 JEPA updates. Per world, 256 training transitions with 5% output bit corruption, 192 held-out examples, plus four wholly reserved settings with all 64 initial contexts. Preserve the built-in streams [11900, base, part] for the world, [11901, base, part] for control and [89711, base, part] for vision. Export the first model, without selection by performance. Keep the final seeds separate from smoke, timing, development and unit tests. No tuning on final results.

## Limits and return

Pre-smoke estimate is 2–15 minutes, below 2 GiB CUDA allocator use, 4 GiB host and 1.1 GB local output. Finish as soon as done. Limit the run to eight hours from smoke including interruptions. Keep the atomic block checkpoints, partial summaries, 25-minute watchdog, 2 GiB CUDA allocator cap and 14 GiB process guard. Stop on pressure, missed checkpoints, errors or deadline risk before reaching 20 GiB GPU, 16 GiB host or 20 GB local output. No automatic retries. For owner-directed recovery only, restore the exact variables, output directory, code and environment and append `--resume` to the full command. Retain the original smoke and deadline.

On completion or failure, return to the mailbox branch preserving intervening commits. Publish only a screened `report.md`, `smoke.json`, `summary.json` and `model.json` when available under `results/011-adaptive-world/`. Keep the combined return below 1 MiB and the report under 64 KiB. Include code revision, status, completed blocks, tests and any skips, parity, time and memory peaks. Report the four decisions, selection frequencies, exact and bit scores, clean and noisy filtering, autonomous forecasts through step 16, target bit and full-state planning results with and without partial observations, JEPA decoding, all five readouts with full, dim and missing cues, and caveats. Distinguish total, JEPA, Walsh, inference, control and head times. Include the GPU and CPU split, throughput and model sizes. Leave `attachment.npz` under the local output directory only. Keep the 105 score columns and denominators. Keep block scores and digests intact for [CPU replay](../binary/bridge_verify.py). On failure include the phase, screened reason and any usable partial results. Keep paths, logs, live files and checkpoints private.
