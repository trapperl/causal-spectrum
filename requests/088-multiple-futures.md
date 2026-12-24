# 088 · Do weighted future paths improve forecasts through hidden switches?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/ADAPT.md). Review the code first. Use the shared GPU lock and an isolated clean checkout of the exact code commit with the existing project environment. Handle ready requests 087–089 independently in numerical order, one at a time. Preserve existing work. No downloads, installations, unrelated reads, tuning or resubmission of prior scored runs.

Rebuild 081 from seed 18100000, streams 75001 and 75005. Require its positions and model digest. Use 24 new 128 × 128 boards, one command sequence per world, one calibration step and 16 eight-step blocks per board. Use streams 84003 and 84004 for boards and forcing, 86001 for commands and 86002 for the hidden schedule. Three switches per board with minimum 16-step dwell. Do not reveal the schedule, true law or scoring mask to inference.

Lock 17 paths before each block. Stay in the last inferred law or switch at any of eight steps to either alternative. Divide change probability (1 + c) / (5 + b) equally over the switch paths, counting c earlier blocks with an observed change among b completed blocks on that board. Infer changes by comparing predictions with observations. Require exact CPU/CUDA agreement on 531,441 model votes, 1,007,812,608 forecast cells and 113,246,208 endpoint masses. Use 086 single commitment, blind majority, uniform paths, a fixed one-fifth risk and the three constant paths as controls.

Pair by independent board. Require supported reductions in normalized Brier score at step eight against single commitment and uniform on law-sensitive cells overall. Also require supported gains against single commitment on sensitive cells of disrupted blocks and on all interior cells overall. Require the lower bound for sensitive accuracy change versus single on uninterrupted blocks above −0.01. Report Brier and hard accuracy for both masks, all 72 disrupted and 312 uninterrupted blocks separately, inferred risk, false alarms, memory, timing and exposure. Report the effects versus fixed risk and versus constant paths as separate conclusions. A probability improvement need not change the top guess.

## Run from the pinned project root

Use commit `1be5d7ddc0e91e57e6970580bab61908a9abc929`. The final argument pins the complete test suite. Run the following command once.

~~~sh
timeout --kill-after=3s 576s bash binary/adapt_job.sh 088 1be5d7ddc0e91e57e6970580bab61908a9abc929 74fa763222b0b142fb57d5b5fb6083227a8cafdc83c39dc4725b50990b34b1c6
~~~

The [job script](../binary/adapt_job.sh) checks the checkout, suite, RTX 4090 and all 182 tests without skips. It runs smoke, full and independent record review in sequence under `runs/088-multiple-futures/`. Require smoke seed 18799800, fingerprint `c3351eed888e9a447625a2783ce8b755289d6f17419f37ed82c073eb247cdbcc` and 531,441 base vote entries. Skip development pilot 15200088. Reserve 18800000 for the single full run. Use exact integer agreement, including all device cross-checks, and absolute tolerance 1e-12 on derived statistics.

Report positive gains in favor of the candidate with one paired standard error. Use unrounded values. Gains above two standard errors are supported, below minus two are adverse and otherwise inconclusive. A lower bound subtracts two standard errors. No multiplicity adjustment. Include adverse comparisons and distinguish secondary findings from the main decision. A negative scientific result completes the study.

## Resources and return

Estimate one to five minutes, under 5 GiB GPU and 7 GiB host, under 100 MB local output and under 1 MiB public output. The runner limits the CUDA allocator to 8 GiB, checks host usage against 12 GiB, rejects smoke estimates above 420 seconds and limits each stage to 500 seconds. Stop the job within 579 seconds including shutdown. The three commands together have a ceiling below 29 minutes. Respect the shared 20 GiB GPU, 16 GiB host and 20 GB disk limits.

Stop this request on a lock or checkout conflict, failed check, excessive estimate, resource error, timeout or other execution failure. Return the failed stage, reason and safe partial records. No automatic retry. A completed results folder closes this request.

On success return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/088-multiple-futures/` on binary-causal-spectrum. Include the code commit, versions, seeds, tests, resource peaks, whole-run time and per-device search, fit and prediction timings where applicable. Distinguish model costs from the rest of the task. Label board energy as whole-task including CPU checks and display activity, or unavailable. Keep the report under 64 KiB and all public files together under 1 MiB. Exclude raw data, checkpoints, private paths, credentials and logs.
