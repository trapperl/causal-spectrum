# 131 · Combine the frozen 129 decoder with the 130 forest optimizer

Please review and run [131](../binary/BRIDGE131.md) once on the owner's RTX 4090 following [COMPUTE.md](../COMPUTE.md). This is an evaluation. Preserve prior runs and leave all fitted models frozen. Use the existing project environment and shared GPU lock. No installs, downloads, external services, training runs, weight selection or tuning. Stop if `results/131-bridge/` already exists on binary-causal-spectrum, if a 131 job already exists or if another GPU job holds the lock.

## Local inputs and pinned command

Use a clean isolated worktree at **6d6f9485a5923727379f19c606d247855a91cd59** with the existing project .venv available at its root. Create a new ignored directory `runs/131-input/` there. From the retained 129 worktree's `runs/129-rank/` (normally `runs/wt/129/runs/129-rank/` relative to the main checkout), copy only `decoder.pt` and `ranker.pt` into `runs/131-input/` as regular read-only files. Keep the originals untouched. Use no symlinks for the inputs, no checkpoint file and no substitutions. If either export is unavailable or differs from [the published 129 summary](../results/129-rank/summary.json), stop and report. The pinned tree contains the small 130 table.

Run exactly once from the pinned repository root under the shared lock.

~~~sh
timeout --kill-after=20s 1680s bash binary/bridge131_job.sh 6d6f9485a5923727379f19c606d247855a91cd59
~~~

## Question and decision

Does letting the 129 decoder select any guaranteed readable placement improve 16-step forecasts at a fixed budget of 144 new directions? Use the nine policies in the protocol. Test against the original 129 variance menu, frozen 129 ranker, matched parity solver and complete 130 integer system on both familiar and transfer worlds. Each of the eight mean paired reductions in total cell errors must exceed twice its paired standard error. A miss is a completed negative result. Report the 1% check, fixed vertical comparison and paired placement/decoder interaction separately.

## Gates and seeds

Require all 87 tests without skips, full export digests, decoder dependency, table digest and practice fingerprint. Require exact CPU/GPU agreement on discrete motion, menu and trajectory checks and tiny FP32 network agreement within absolute 0.00002 plus relative 0.0002. Use the 129 BF16 inference protocol on CUDA. All generated worlds stay local.

Practice roots are 16100131 and 16100132. Reserve 23100000 and 23100001 for the sole final evaluation of 512 batches of 32 worlds per stream. Use menu root 15900129 with offsets 1310000, 1311000, 1312000 and 1313000 respectively. The loader checks the original frozen model identities. No new initialization is scored.

## Cost and stopping

Rough estimate 5–15 minutes total, 3–9 GiB GPU, 2–6 GiB host, under 250 MB of additional local inputs and outputs excluding the checkout. Require 19 GiB free VRAM at preflight. Use a 17 GiB allocator cap and 12 GiB host process guard within the project ceilings of 20 and 16 GiB. The 1,680-second wall limit includes preflight. Stop before scoring if the measured projection with 30% and 60 seconds added exceeds the remaining time after the 60-second internal reserve. Finish promptly when done.

Stop on any checkout, duplicate, lock, input, test, fingerprint, parity, certificate, resource, numerical or execution failure. Preserve partial output if any. No automatic retry or changes to the design.

## What to return

Keep `runs/131-input/` and `runs/131-bridge/` local. On completion, screen and publish only `summary.json` and `report.md` under `results/131-bridge/` on binary-causal-spectrum. On execution failure publish the stage and reason with screened `partial.json` if available. Keep the whole public submission below 1 MiB. Exclude weights, raw worlds, private paths, logs and credentials.

Include the code commit, versions, digests, preflight results, projection, time and peak memory. If utilization samples are available, label their source. Report all eight gains with standard errors, relative reductions, wins/ties/losses, mean errors, exact paths, first-step misses, direction accuracy and command frequencies. Include actual board agreement, the vertical-only comparison, the crossed forest comparisons and results by global versus regional pairing. State any adverse results clearly. No further jobs.
