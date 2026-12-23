# 004 · When is an independent check worth paying for?

**Queued behind 003.** Please keep this pending if 003 is active. Do not touch its checkout, start a competing job or create a results folder while waiting. When 003 has finished successfully and its report is published, review this code and run 004 under [the overnight rules](../COMPUTE.md#overnight-runs). It may continue during the workday. If 003 failed, report the dependency failure and stop. One GPU job at a time.

Use exact code commit `f91c3838f3775bb0e4446f5bb035167877935eba` on `binary-causal-spectrum`. Preserve local work. Use the existing project environment only. No downloads, new packages or work outside this project.

## Question

Can a binary model learn to pay for up to seven second opinions when a real reversal looks exactly like a shared sensor fault? Fit the primary policy from 003 on separate seeds. Learn the verification policy from noisy future feedback, then freeze it for the clean audit. Compare against the original decision, zero checks, all seven, and the best fixed count chosen on development data.

Expect positive paired cost gain for adaptive versus fixed in the standard independent condition. Negative gain counts against that hypothesis. Treat gains within two block standard errors of zero as inconclusive. Report coverage, answered accuracy, mean extra checks and cost together. Compare prices 4, 16 and 64 per check. All policies pay the same primary effort. A wrong bit costs 1,024 points averaged over 64 audit bits and abstention costs 352.

Compare true inversions with common faults. In half and shared conditions the second source inherits the systematic fault on half or all faulty episodes. Report both the frozen independent policy and the policy trained with matching source conditions. The latter is a separate control. The stress panel replaces paired faults with random answers.

## Commands from the repository root

After review and checkout of the pinned revision, run these stages in order. Stop if the revision, environment, CUDA checks or output directory are wrong.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=f91c3838f3775bb0e4446f5bb035167877935eba
OUT=runs/004-second-opinion
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/004-tmp
export TMPDIR="$PWD/runs/004-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_opinion*.py' -v || exit 1
.venv/bin/python binary/opinion_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT"
~~~

Require successful exit, ready status, CUDA device, expected revision, exact CPU digest and 5,760 CUDA/CPU prefix comparisons. Smoke uses base 499800 at offsets 0, 10, 20, 30, 40 and 50. Timing uses one separate full-size block at base 499900. Report throughput and estimated full time. If smoke indicates insufficient time, stop and report. Otherwise continue in the same shell.

~~~sh
.venv/bin/python binary/opinion_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT"
~~~

Use 640 blocks of 12 seeds with 61,440 episodes per seed. For block j from 0 to 639 use base 500000 + 100j. Offsets 0 and 1 train the primary, 2 and 3 train verification, 10 and 11 select settings. Reserve offsets 20–23 for standard paired evaluation and 30–31 for stress tests. Do not tune on final scores.

## Limits and return

Hard nine-hour cap from the start of 004 smoke including any interruption. Estimate roughly 4–7 hours based on 003, subject to measured timing. Finish as soon as done. Expect under 4 GiB each of GPU and system memory, under 1 GiB local output. Stop on pressure, errors, parity failures, stalls, or before 20 GiB GPU, 16 GiB host or 20 GB local output. The allocator cap is 2 GiB. Each completed block saves an atomic checkpoint and a partial summary. A separate 25-minute progress timer stops stalled work. No automatic retries. For owner-directed recovery only, restore the same variables, commit, environment and directory, then repeat the full command with `--resume` without repeating smoke. It retains the original deadline.

After completion or failure, return to the mailbox branch and publish only sanitized `smoke.json`, `summary.json` and a short `report.md` under `results/004-second-opinion/`. Keep combined public output under 1 MiB. Include status, commit, completed blocks, timings, peak memory, comparisons above and any limitation. On failure include the phase, sanitized cause and available partial results. Keep logs and checkpoints local.
