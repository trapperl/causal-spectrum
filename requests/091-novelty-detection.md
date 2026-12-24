# 091 · Can the learner recognize that none of its familiar rules fits?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/CONTINUAL.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 090–092 independently in order, one job at a time. Preserve existing work. No downloads, installations, unrelated reads, tuning or resubmission of earlier scored runs.

Rebuild the frozen 081 model from seed 18100000 with streams 75001 and 75005. Require its positions, model digest and exact CPU/CUDA agreement on all 531,441 votes. Use only project-generated 128 × 128 worlds. No simulator calls in inference. Keep true materials, switch times and diagnostic masks in the scorer. Exclude the outer rim and edited rows.

Use 24 independent matched pairs. Each twin receives 32 steps with identical public inputs and three hidden switches. At the final switch a random twin encounters 089's unfamiliar diagonal-only law. Its twin gets another familiar law. Derive child seeds with streams 91001 for online learning and 91002 for transfer, then 84003/84004 and 91003 under each child. Use 91004 only in the scorer for the hidden schedule. Require matched forecasts through the first unfamiliar transition.

Compare four learned slots, command-masked learning with four slots, familiar-only selection and persistence. The predictor gets no signal about when learning should begin. Lock all predictions before revealing the outcome, then route by interior error using the fixed 1% refinement and 5% allocation thresholds, command coverage and circular replacement in the design. Freeze all tables and selections before opening new paired boards for four one-step transfer predictions under the last law. Require equality on 481,296,384 candidate cells, lookup keys, counts and all update votes.

Require at least 90% detection within two observations. Allow at most 1% false allocations on familiar switch steps and separately on familiar non-switch steps, and at most 10% of novel episodes with repeat allocations. Require at least 80% diagnostic accuracy over the last two learning steps and supported gain over surprise. On frozen novel transfer require diagnostic accuracy and motion IoU each at least 0.80, each with supported gains over both familiar and masked controls, plus at least 5% activity and diagnostic coverage. Require the familiar twin's transfer motion gain lower bound over familiar selection above −0.01.

Report detection lags, misses, false alarms, the learning curve, all eight checks and both transfer conditions. Include repeated allocations by the masked learner. Describe the disadvantage of familiar selection on diagnostic cells and why all-cell motion matters. Give occupied and reserved memory, update counts and device timings.

## Run from the pinned project root

Use commit `f68c5e453d742bd08db22b506843b8c66fc93565`. The last argument pins the complete suite. Run this command once.

~~~sh
timeout --kill-after=3s 576s bash binary/continual_job.sh 091 f68c5e453d742bd08db22b506843b8c66fc93565 474552bc1068d3c80eee6989e8f54b2f91fea38480db63f6b894e85d4dbf33f8
~~~

The [job script](../binary/continual_job.sh) checks the checkout, suite, RTX 4090 and all 211 tests without skips. It runs smoke, full and record review in sequence under `runs/091-novelty-detection/`. Require smoke seed 19099800, fingerprint `f78e99db5abc91be8fdeea30089ba5ca5088ec9c131e600683357774157f8791`, 531,441 base votes and 80,216,064 test candidate cells. Skip the development pilot 15200091. Reserve 19100000 for a single full run.

Use exact integer agreement and absolute tolerance 1e-12 for replaying derived statistics. Report paired gains and one standard error across the 24 independent boards or pairs. Positive favors the candidate. A supported gain exceeds two standard errors, an adverse gain is below minus two and a lower bound subtracts two. Use unrounded decisions without multiplicity adjustment. Include adverse and inconclusive comparisons. A scientific miss completes the study.

## Resources and return

Estimate one to four minutes, under 5 GiB GPU and 8 GiB host, under 100 MB local output and under 1 MiB public output. The CUDA allocator cap is 8 GiB and the host guard is 12 GiB. Do not begin scoring if the smoke projection exceeds 420 seconds. The stage watchdog is 500 seconds. Stop within 579 seconds per command including shutdown. All three commands together have a ceiling below 29 minutes. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk.

Stop this request on a lock or checkout conflict, failed check, excessive estimate, resource error, timeout or execution failure. Return the stage, reason and safe partial records. No automatic retries. An existing results folder closes the request.

On success publish screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/091-novelty-detection/` on binary-causal-spectrum. Include the code commit, versions, seeds, tests, peaks, whole-run duration, position search and per-device fit and prediction costs. Separate model work from CPU checks, simulation and review. Label energy as whole-task including CPU checks and display activity, or unavailable. Keep the report under 64 KiB and all public files together under 1 MiB. Exclude raw boards, checkpoints, private paths, credentials and logs.
