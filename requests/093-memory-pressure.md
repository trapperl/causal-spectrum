# 093 · Can compact memory keep more unfamiliar rules under the same byte limit?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/EXTEND.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 093–095 independently in order, one job at a time. Preserve existing work. No downloads, installations, unrelated reads, tuning or resubmission of earlier scored runs.

For full scoring, rebuild the frozen 081 conditional model from seed 18100000 with streams 75001 and 75005. Require its ten positions, model digest and exact CPU/CUDA agreement on all 531,441 votes. Use project-generated 128 × 128 test worlds. Keep true materials, switch times and diagnostic masks out of inference. Exclude the outer rim and edited rows.

Use 24 worlds of 65 steps with 13 intervals. Three new rules are introduced and then return in independently shuffled orders. Use streams 84003, 84004, 93001 and 93002. Compare compact3 with dense2 under a 3,129,655-byte persistent budget, compact2 at equal capacity to dense2 and dense3 above budget. Require CPU/CUDA agreement on 1,115,947,008 candidate cells, updated counts and votes. Rank stored predictions after observing the first return step and issue a separate second-step forecast before any writes.

Require dense2 displacement before a return in every world. Require compact3 motion IoU of at least 0.80 late in introductions, on strict probes and on ordinary second steps after a return. Strict gain must be supported over both two-slot controls with lower bound above −0.02 versus dense3. Ordinary second-step gain must be supported over dense2. Require 90% pristine returns, familiar settled IoU of 0.90, at most 1% false allocations on familiar steps and 5% activity. Report the eight checks, per-rule and total pristine returns out of 72, slot history totals, all motion comparisons, byte costs, lookup and update costs. Distinguish retention from relearning.

## Run from the pinned project root

Use commit `994b9ef3a2d0b7d3deea3bf268f8a20a930988a8`. The last argument pins the complete suite. Run this command once.

~~~sh
timeout --kill-after=3s 576s bash binary/extend_job.sh 093 994b9ef3a2d0b7d3deea3bf268f8a20a930988a8 b971b75597c9eaa4cc1ee71ae9059f1bf85437e4520eb2de2b87e75aa343b0c9
~~~

The [job script](../binary/extend_job.sh) checks the checkout, suite, RTX 4090 and all 238 tests without skips. It runs smoke, full and record review in sequence under `runs/093-memory-pressure/`. Require smoke seed 19299800, fingerprint `b76d1cee52b2d2ea65ad90a350e26bb2a27c6e7457ba597848e97cdffcfdfbfc`, 531,441 base votes and 148,504,576 candidate cells. Skip the development pilot 15200093. Reserve 19300000 for a single full run.

Require exact integer agreement and absolute tolerance 1e-12 for replaying derived statistics. Report paired gains and one standard error across the 24 independent worlds or board pairs. Positive favors the candidate. A supported gain exceeds two standard errors, an adverse gain is below minus two and a lower bound subtracts two. Use unrounded decisions without multiplicity adjustment. Include adverse and inconclusive comparisons. A scientific miss completes the study.

## Resources and return

Estimate one to five minutes, at most 8 GiB GPU and about 8 GiB host, under 100 MB local output and under 1 MiB public output. The CUDA allocator cap is 8 GiB and the host guard is 12 GiB. Do not begin scoring if the smoke projection exceeds 420 seconds. The stage watchdog is 500 seconds. Stop within 579 seconds per command including shutdown. All three commands together have a ceiling below 29 minutes. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk.

Stop this request on a lock or checkout conflict, failed check, excessive estimate, resource error, timeout or execution failure. Return the stage, reason and safe partial records. No automatic retries. An existing results folder closes the request.

On success publish screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/093-memory-pressure/` on binary-causal-spectrum. Include the code commit, versions, seeds, tests, peaks, whole-run duration, position search and per-device fit and prediction costs. Separate model work from CPU checks, simulation and review. Label energy as whole-task including CPU checks and display activity, or unavailable. Keep the report under 64 KiB and all public files together under 1 MiB. Exclude raw boards, checkpoints, private paths, credentials and logs.
