# 092 · Can a world model remember two new laws when they return?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/CONTINUAL.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 090–092 independently in order, one job at a time. Preserve existing work. No downloads, installations, unrelated reads, tuning or resubmission of earlier scored runs.

Rebuild the frozen 081 model from seed 18100000 with streams 75001 and 75005. Require its positions, model digest and exact CPU/CUDA agreement on all 531,441 votes. Use only project-generated 128 × 128 worlds. No simulator calls in inference. Keep true materials, switch times and diagnostic masks in the scorer. Exclude the outer rim and edited rows.

Use 24 independent continuous worlds of 72 steps with no resets or material cues. Use 84003/84004 for scenery and interventions, 92001 for randomized command pairs and 92002 for the hidden order and lengths. Alternate familiar intervals with two unfamiliar rules, diagonal-only and lateral-only, each seen twice in randomized order. Controls are the same learner with just one replaceable slot and a selector restricted to the three familiar tables.

Use four learned slots, fixed 1% refinement and 5% allocation thresholds, command coverage and circular replacement. Lock each prediction before seeing the transition. On every eligible step rank existing candidates against the observation and commit a separate prediction for the following step before updating any counts. Keep the separate probe out of the ordinary learner. Require exact CPU/CUDA equality on 787,218,432 candidate cells including these probes, lookup keys, counts and all update votes.

Require at least 0.80 late first-encounter motion IoU and supported gain versus familiar selection. Both the ordinary and pre-write second-transition predictions on returns must reach 0.80 motion IoU and beat both controls with support. Require at least 90% of 48 returns to select the original learned slot after one observation with no intervening writes to it, including that return transition. Require settled familiar motion IoU at least 0.90 with gain lower bound above −0.01 versus familiar selection, false allocations on at most 1% of familiar steps and at least 5% movement overall.

Report all seven checks, surprise costs, the separate pre-write scores for each new rule, ordinary online scores, slot use, writes, replacements, recognition and occupancy. Count independent worlds for comparisons. Preserve the distinction between recognition after one observation and anticipating a change. These forecasts receive the current board each step.

## Run from the pinned project root

Use commit `f68c5e453d742bd08db22b506843b8c66fc93565`. The last argument pins the complete suite. Run this command once.

~~~sh
timeout --kill-after=3s 576s bash binary/continual_job.sh 092 f68c5e453d742bd08db22b506843b8c66fc93565 474552bc1068d3c80eee6989e8f54b2f91fea38480db63f6b894e85d4dbf33f8
~~~

The [job script](../binary/continual_job.sh) checks the checkout, suite, RTX 4090 and all 211 tests without skips. It runs smoke, full and record review in sequence under `runs/092-continual-recall/`. Require smoke seed 19199800, fingerprint `6e9f2fcaa7c798f250b221aaa5468f06a14fcc407df8d595abad6b3633ca3332`, 531,441 base votes and 98,172,928 test candidate cells. Skip the development pilot 15200092. Reserve 19200000 for a single full run.

Use exact integer agreement and absolute tolerance 1e-12 for replaying derived statistics. Report paired gains and one standard error across the 24 independent boards or pairs. Positive favors the candidate. A supported gain exceeds two standard errors, an adverse gain is below minus two and a lower bound subtracts two. Use unrounded decisions without multiplicity adjustment. Include adverse and inconclusive comparisons. A scientific miss completes the study.

## Resources and return

Estimate one to five minutes, under 5 GiB GPU and 8 GiB host, under 100 MB local output and under 1 MiB public output. The CUDA allocator cap is 8 GiB and the host guard is 12 GiB. Do not begin scoring if the smoke projection exceeds 420 seconds. The stage watchdog is 500 seconds. Stop within 579 seconds per command including shutdown. All three commands together have a ceiling below 29 minutes. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk.

Stop this request on a lock or checkout conflict, failed check, excessive estimate, resource error, timeout or execution failure. Return the stage, reason and safe partial records. No automatic retries. An existing results folder closes the request.

On success publish screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/092-continual-recall/` on binary-causal-spectrum. Include the code commit, versions, seeds, tests, peaks, whole-run duration, position search and per-device fit and prediction costs. Separate model work from CPU checks, simulation and review. Label energy as whole-task including CPU checks and display activity, or unavailable. Keep the report under 64 KiB and all public files together under 1 MiB. Exclude raw boards, checkpoints, private paths, credentials and logs.
