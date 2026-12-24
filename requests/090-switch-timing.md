# 090 · Can elapsed time predict material changes and improve eight-step forecasts?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/CONTINUAL.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 090–092 independently in order, one job at a time. Preserve existing work. No downloads, installations, unrelated reads, tuning or resubmission of earlier scored runs.

Rebuild the frozen 081 model from seed 18100000 with streams 75001 and 75005. Require its positions, model digest and exact CPU/CUDA agreement on all 531,441 votes. Use only project-generated 128 × 128 worlds. No simulator calls in inference. Keep true materials, switch times and diagnostic masks in the scorer. Exclude the outer rim and edited rows.

Revisit the comparison 088 missed. Learn timing from 64 separate boards using a child seed derived with stream 90001. Freeze the count table before generating 24 test worlds with the reserved seed. Both populations use 84003/84004 and 86001/86002. Each board has one calibration transition, 128 steps, three hidden changes and a minimum dwell of 16 steps. Never supply the schedule, material labels or minimum dwell to the estimator. Use observed prediction errors to infer changes.

Group training blocks by elapsed time at issue in four-step bins. For c changed and q quiet blocks in a bin, assign change probability (1 + c) / (5 + c + q). Compare against 088's running per-board risk, the same training counts pooled across ages, fixed 20% risk and single commitment. Lock the same 17 possible paths before each block. Check exact CPU/CUDA equality on 405,798,912 timing-phase forecast cells, the timing table, 1,007,812,608 test forecast cells and 94,371,840 endpoint masses.

Require supported gains over cumulative and pooled risk on both switch-event Brier and step-eight sensitive-cell Brier. Also require supported sensitive-cell Brier gain versus single overall and a lower bound above −0.01 on sensitive accuracy change versus single in quiet blocks. Report the fixed-risk comparison separately. Return the timing counts, risk on changed and quiet blocks and immediately after changes, inferred events and false alarms. Report all boards, 72 disrupted and 312 quiet blocks separately, including both normalized Brier and hard accuracy for sensitive and all interior cells. The final sensitivity mask is for scoring only.

## Run from the pinned project root

Use commit `f68c5e453d742bd08db22b506843b8c66fc93565`. The last argument pins the complete suite. Run this command once.

~~~sh
timeout --kill-after=3s 576s bash binary/continual_job.sh 090 f68c5e453d742bd08db22b506843b8c66fc93565 474552bc1068d3c80eee6989e8f54b2f91fea38480db63f6b894e85d4dbf33f8
~~~

The [job script](../binary/continual_job.sh) checks the checkout, suite, RTX 4090 and all 211 tests without skips. It runs smoke, full and record review in sequence under `runs/090-switch-timing/`. Require smoke seed 18999800, fingerprint `4e7e877603379bb73d1d1a1a0c0518b8fdbc3df11a779a5090614f5d4ecc714d`, 531,441 base votes and 126,124,032 test candidate cells. Skip the development pilot 15200090. Reserve 19000000 for a single full run.

Use exact integer agreement and absolute tolerance 1e-12 for replaying derived statistics. Report paired gains and one standard error across the 24 independent boards or pairs. Positive favors the candidate. A supported gain exceeds two standard errors, an adverse gain is below minus two and a lower bound subtracts two. Use unrounded decisions without multiplicity adjustment. Include adverse and inconclusive comparisons. A scientific miss completes the study.

## Resources and return

Estimate one to five minutes, under 6 GiB GPU and 8 GiB host, under 100 MB local output and under 1 MiB public output. The CUDA allocator cap is 8 GiB and the host guard is 12 GiB. Do not begin scoring if the smoke projection exceeds 420 seconds. The stage watchdog is 500 seconds. Stop within 579 seconds per command including shutdown. All three commands together have a ceiling below 29 minutes. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk.

Stop this request on a lock or checkout conflict, failed check, excessive estimate, resource error, timeout or execution failure. Return the stage, reason and safe partial records. No automatic retries. An existing results folder closes the request.

On success publish screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/090-switch-timing/` on binary-causal-spectrum. Include the code commit, versions, seeds, tests, peaks, whole-run duration, position search and per-device fit and prediction costs. Separate model work from CPU checks, simulation and review. Label energy as whole-task including CPU checks and display activity, or unavailable. Keep the report under 64 KiB and all public files together under 1 MiB. Exclude raw boards, checkpoints, private paths, credentials and logs.
