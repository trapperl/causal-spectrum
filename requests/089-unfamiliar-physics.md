# 089 · Can eight observed transitions teach a fourth law that transfers to a new board?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/ADAPT.md). Review the code first. Use the shared GPU lock and an isolated clean checkout of the exact code commit with the existing project environment. Handle ready requests 087–089 independently in numerical order, one at a time. Preserve existing work. No downloads, installations, unrelated reads, tuning or resubmission of prior scored runs.

Rebuild 081 from seed 18100000, streams 75001 and 75005, preserving its selected positions and digest. The fourth rule appears only in the scorer. It moves grains diagonally with the command when the side and landing sites are free and otherwise leaves them still. No vertical fallback. Use 24 independent pairs of 128 × 128 boards. Derive child seeds with streams 89001 for learning and 89002 for transfer. Use 84003 and 84004 under each child for scenery and forcing, 89003 for balanced command pairs.

Commit each prediction before revealing the transition. After each of eight observations update independent integer prefix counts using visible interior cells only. Each learner receives 124,992 examples. No new material label, diagnostic mask, simulator output for alternative laws or future frame may enter the predictor. Freeze before opening each fresh transfer board. Commit a full eight-step uncorrected path before any transfer feedback. Also score eight one-step forecasts with the actual previous frames. Keep all counts and selector memory frozen throughout transfer.

Require CPU/CUDA equality on 531,441 base votes, all counts and 68,024,448 update votes, lookup keys and 47,185,920 raw forecast cells. Pair by episode. Compare with command-masked learning, selection among the familiar laws and persistence. Require at least 80% accuracy on cells where all three familiar rules disagree with truth, both over the last two learning steps and on one-step transfer. Require both to beat all controls with support, and late learning to beat the first step with support. Also require one-step transfer motion IoU at least 0.80 with supported gains over every control and at least 5% each activity and diagnostic coverage on transfer.

Return the learning curve, transfer results and the separate uncorrected final transition, timings, memory and per-control comparisons. Explain the familiar selector's disadvantage on the diagnostic subset. The experiment supplies the learning window and the selected input positions. It tests whether a new rule can be learned from observations and reused.

## Run from the pinned project root

Use commit `1be5d7ddc0e91e57e6970580bab61908a9abc929`. The final argument pins the complete test suite. Run the following command once.

~~~sh
timeout --kill-after=3s 576s bash binary/adapt_job.sh 089 1be5d7ddc0e91e57e6970580bab61908a9abc929 74fa763222b0b142fb57d5b5fb6083227a8cafdc83c39dc4725b50990b34b1c6
~~~

The [job script](../binary/adapt_job.sh) checks the checkout, suite, RTX 4090 and all 182 tests without skips. It runs smoke, full and independent record review in sequence under `runs/089-unfamiliar-physics/`. Require smoke seed 18899800, fingerprint `145bf77a386c136b47dd6ae61b723a85afd671794526a29a6e45bbf6736a52c7` and 531,441 base vote entries. Skip development pilot 15200089. Reserve 18900000 for the single full run. Use exact integer agreement, including all device cross-checks, and absolute tolerance 1e-12 on derived statistics.

Report positive gains in favor of the candidate with one paired standard error. Use unrounded values. Gains above two standard errors are supported, below minus two are adverse and otherwise inconclusive. A lower bound subtracts two standard errors. No multiplicity adjustment. Include adverse comparisons and distinguish secondary findings from the main decision. A negative scientific result completes the study.

## Resources and return

Estimate one to four minutes, under 5 GiB GPU and 7 GiB host, under 100 MB local output and under 1 MiB public output. The runner limits the CUDA allocator to 8 GiB, checks host usage against 12 GiB, rejects smoke estimates above 420 seconds and limits each stage to 500 seconds. Stop the job within 579 seconds including shutdown. The three commands together have a ceiling below 29 minutes. Respect the shared 20 GiB GPU, 16 GiB host and 20 GB disk limits.

Stop this request on a lock or checkout conflict, failed check, excessive estimate, resource error, timeout or other execution failure. Return the failed stage, reason and safe partial records. No automatic retry. A completed results folder closes this request.

On success return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/089-unfamiliar-physics/` on binary-causal-spectrum. Include the code commit, versions, seeds, tests, resource peaks, whole-run time and per-device search, fit and prediction timings where applicable. Distinguish model costs from the rest of the task. Label board energy as whole-task including CPU checks and display activity, or unavailable. Keep the report under 64 KiB and all public files together under 1 MiB. Exclude raw data, checkpoints, private paths, credentials and logs.
