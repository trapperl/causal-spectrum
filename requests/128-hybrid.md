# 128 · Can a trained model use a provably readable board?

Please review and run [experiment 128](../binary/HYBRID128.md) once under the [compute procedure](../COMPUTE.md) on the RTX 4090. Evaluation only. Reuse all three frozen 126 exports. No optimizer on those weights, training, tuning, downloads, installs or external services. Use the existing project environment and shared GPU lock. Preserve prior work. Stop if results/128-hybrid exists on binary-causal-spectrum or another 128 run exists.

## Pinned checkout and local inputs

Use a clean isolated checkout at **cc2adf123846f9706f81f45b2e6dad01f674d329** with the existing .venv available at its root. In that checkout create a fresh ignored directory `runs/128-input/`. From the retained 126 worktree's `runs/126-inquiry/` (normally `runs/wt/126/runs/126-inquiry/` relative to the main repository) copy only **large.pt**, **small.pt** and **transformer.pt** into this directory as regular files. Make the copies read-only. Leave all originals untouched. Do not use checkpoint.pt, a symlink, a different export or a new training run. The loader verifies file sizes and full SHA-256 digests against [126's summary](../results/126-inquiry/summary.json) before deserializing with weights_only, and checks identity and strict state keys. If unavailable or different, stop and report.

Run exactly once from the pinned root.

~~~sh
timeout --kill-after=20s 1500s bash binary/hybrid128_job.sh cc2adf123846f9706f81f45b2e6dad01f674d329
~~~

## Question and gates

With four initial observations and one more 36-grain board, can the large network use the 127 forest criterion to prioritize uncertain directions and complete the remaining unknowns? Require hybrid motion IoU to beat large active, small active and the count design with an untrained spatial vote separately on both streams. All six gains must exceed two paired world standard errors. Report misses, paths and same-question comparisons separately. The larger action set and supplied family of 26 masks are part of the design.

Require 51 tests with zero skips, the pinned input fingerprint and tiny FP32 CPU/GPU agreement within absolute 0.00002 plus relative 0.0002. Hold all three models in evaluation mode. Keep integer computation on CPU. Training seeds were 126013 (large), 126011 (small) and 126012 (transformer). Use practice roots 15800128 and 15800129. Reserve 22800000 and 22800001 exclusively for the one paired final pass of 64 batches of 64 worlds per stream. The launcher tests remap any synthetic runner fixtures to practice roots.

## Cost and stopping

Estimate 2–8 minutes, under 6 GiB GPU, 5 GiB host, 0.84 GB in private input copies and under 1 MB in aggregate outputs. Require 19 GiB free VRAM. Use the 17 GiB allocator cap, 12 GiB host guard and total limits of 20 GiB GPU, 16 GiB host, 20 GB local and less than 1 MiB public. Hard wall limit 1,500 seconds including tests. Stop before evaluation if 128 times the slower practice batch plus 30% and 60 seconds exceeds the remaining internal budget. No automatic retries or resumption.

Stop on any checkout, lock, identity, test, time, resource, execution, numeric or consistency failure. An incorrect or lost certificate, unreadable designed placement or failed replay by any constrained completion invalidates the run. A missed performance target is a completed result.

## Return

Keep local inputs and `runs/128-hybrid/` private. On success screen and return only `summary.json` and `report.md` in `results/128-hybrid/` on binary-causal-spectrum. Include commit, versions, fingerprints, tests, seeds, elapsed time, projected and measured cost, peak memory, primary gains with standard errors, and decisions. Include exact counts of board pairs and eight-step paths, learned choice and completion controls, and typical certified versus unresolved links. Use the unrounded counts. Label energy unmeasured unless measured.

On failure return a screened reason, stage and partial.json if available. Keep the complete public submission under 1 MiB. Never publish raw worlds, logs, paths to private files, credentials or model weights. Do not edit or resubmit this request.
