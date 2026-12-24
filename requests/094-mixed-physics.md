# 094 · Can learned local rules predict motion across hidden material boundaries?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/EXTEND.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 093–095 independently in order, one job at a time. Preserve existing work. No downloads, installations, unrelated reads, tuning or resubmission of earlier scored runs.

For full scoring, rebuild the frozen 081 conditional model from seed 18100000 with streams 75001 and 75005. Require its ten positions, model digest and exact CPU/CUDA agreement on all 531,441 votes. Use project-generated 128 × 128 test worlds. Keep true materials, switch times and diagnostic masks out of inference. Exclude the outer rim and edited rows.

Use 24 pairs of boards. In each pair twelve hidden horizontal bands share a continuous grain field. Use streams 94001, 94002 and 94003. Infer a 384-byte rule map by row and observed state from 32 steps. Freeze it before a fresh board under the same layout. Require CPU/CUDA agreement on 37,748,736 calibration and 31,457,280 transfer cells. Lock all eight self-fed steps before revealing the first transfer outcome. Separately score one-step forecasts given the real previous board. Keep the known-rule diagnostic isolated.

Require one-step accuracy of at least 0.80 for sensitive cells, sensitive interface cells and exact diagonal crossings. Require motion IoU of at least 0.90 for one-step and 0.80 for uncorrected step 7 to 8. All five metrics need all 24 pairs eligible and supported gains over global and shifted maps. Interface accuracy must also beat row-only with support. Require at least 5% activity and 50 diagonal crossings per world on average. Report all six checks, eligibility, exposure, map agreement by cell state, all comparisons including the diagnostic, and separate calibration and transfer timings.

## Run from the pinned project root

Use commit `994b9ef3a2d0b7d3deea3bf268f8a20a930988a8`. The last argument pins the complete suite. Run this command once.

~~~sh
timeout --kill-after=3s 576s bash binary/extend_job.sh 094 994b9ef3a2d0b7d3deea3bf268f8a20a930988a8 b971b75597c9eaa4cc1ee71ae9059f1bf85437e4520eb2de2b87e75aa343b0c9
~~~

The [job script](../binary/extend_job.sh) checks the checkout, suite, RTX 4090 and all 238 tests without skips. It runs smoke, full and record review in sequence under `runs/094-mixed-physics/`. Require smoke seed 19399800, fingerprint `f21edffd0aa0e90f9401241006ba721e9fcba8ab0778b0e34a3c72026cf70707`, 531,441 base votes, 4,718,592 calibration and 7,864,320 transfer cells. Skip the development pilot 15200094. Reserve 19400000 for a single full run.

Require exact integer agreement and absolute tolerance 1e-12 for replaying derived statistics. Report paired gains and one standard error across the 24 independent worlds or board pairs. Positive favors the candidate. A supported gain exceeds two standard errors, an adverse gain is below minus two and a lower bound subtracts two. Use unrounded decisions without multiplicity adjustment. Include adverse and inconclusive comparisons. A scientific miss completes the study.

## Resources and return

Estimate one to four minutes, at most 8 GiB GPU and about 8 GiB host, under 100 MB local output and under 1 MiB public output. The CUDA allocator cap is 8 GiB and the host guard is 12 GiB. Do not begin scoring if the smoke projection exceeds 420 seconds. The stage watchdog is 500 seconds. Stop within 579 seconds per command including shutdown. All three commands together have a ceiling below 29 minutes. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk.

Stop this request on a lock or checkout conflict, failed check, excessive estimate, resource error, timeout or execution failure. Return the stage, reason and safe partial records. No automatic retries. An existing results folder closes the request.

On success publish screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/094-mixed-physics/` on binary-causal-spectrum. Include the code commit, versions, seeds, tests, peaks, whole-run duration, position search and per-device fit and prediction costs. Separate model work from CPU checks, simulation and review. Label energy as whole-task including CPU checks and display activity, or unavailable. Keep the report under 64 KiB and all public files together under 1 MiB. Exclude raw boards, checkpoints, private paths, credentials and logs.
