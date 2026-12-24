# 087 · Can training support tell us when to trust a longer byte match?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/ADAPT.md). Review the code first. Use the shared GPU lock and an isolated clean checkout of the exact code commit with the existing project environment. Handle ready requests 087–089 independently in numerical order, one at a time. Preserve existing work. No downloads, installations, unrelated reads, tuning or resubmission of prior scored runs.

Replay 085's expanded prose fit and its two reader-boosted baselines. Fit on 419 Markdown files, 4,273,992 training targets. Keep the two original reader samples from 17900000 stream 79001 and 18300000 stream 83001. Use only pinned project sources in the earlier manifests, as bytes. The larger mixed corpus serves the split and novelty checks only. Never execute training data or publish raw text. Open evaluation documents after fitting. Require the published model, vote, prediction and loss checks.

Use training support at the deepest matching depth 7–12 capped at 17. Give the longer distribution weight k / (8 + k), with k = max(support − 1, 0). Compare with six bytes, twelve bytes and a fixed one-quarter long weight. Keep the same 256-byte reader for all four. Verify CPU/CUDA equality on 182,128,640 original vote entries, 355,688 support values and 364,224,512 final votes. Only the scorer can see the target and whether the 32-byte span ending there appeared in training.

Require supported reductions in report loss against both six and twelve. Also require the lower bound of the gain over six to exceed −0.02 bits per byte on unseen report passages and separately on the transfer documents. Pair reports 061–084 by file and 22 JEPA files by their 11 original groups. Report whether adaptive beats the fixed blend separately, including any adverse result. Include accuracy, loss, support histogram, subset coverage, storage and lookup, routing and blending costs. This revisits an existing benchmark and measures next-byte prediction given real history.

## Run from the pinned project root

Use commit `1be5d7ddc0e91e57e6970580bab61908a9abc929`. The final argument pins the complete test suite. Run the following command once.

~~~sh
timeout --kill-after=3s 576s bash binary/adapt_job.sh 087 1be5d7ddc0e91e57e6970580bab61908a9abc929 74fa763222b0b142fb57d5b5fb6083227a8cafdc83c39dc4725b50990b34b1c6
~~~

The [job script](../binary/adapt_job.sh) checks the checkout, suite, RTX 4090 and all 182 tests without skips. It runs smoke, full and independent record review in sequence under `runs/087-adaptive-confidence/`. Require smoke seed 18699800, fingerprint `96a856f9bee77592d8b6210844ed603c50767513d9d8783f747013d4aad3adf7` and 33,134,592 base vote entries. Skip development pilot 15200087. Reserve 18700000 for the single full run. Use exact integer agreement, including all device cross-checks, and absolute tolerance 1e-12 on derived statistics.

Report positive gains in favor of the candidate with one paired standard error. Use unrounded values. Gains above two standard errors are supported, below minus two are adverse and otherwise inconclusive. A lower bound subtracts two standard errors. No multiplicity adjustment. Include adverse comparisons and distinguish secondary findings from the main decision. A negative scientific result completes the study.

## Resources and return

Estimate one to five minutes, under 8 GiB GPU and 10 GiB host, under 100 MB local output and under 1 MiB public output. The runner limits the CUDA allocator to 8 GiB, checks host usage against 12 GiB, rejects smoke estimates above 420 seconds and limits each stage to 500 seconds. Stop the job within 579 seconds including shutdown. The three commands together have a ceiling below 29 minutes. Respect the shared 20 GiB GPU, 16 GiB host and 20 GB disk limits.

Stop this request on a lock or checkout conflict, failed check, excessive estimate, resource error, timeout or other execution failure. Return the failed stage, reason and safe partial records. No automatic retry. A completed results folder closes this request.

On success return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/087-adaptive-confidence/` on binary-causal-spectrum. Include the code commit, versions, seeds, tests, resource peaks, whole-run time and per-device search, fit and prediction timings where applicable. Distinguish model costs from the rest of the task. Label board energy as whole-task including CPU checks and display activity, or unavailable. Keep the report under 64 KiB and all public files together under 1 MiB. Exclude raw data, checkpoints, private paths, credentials and logs.
