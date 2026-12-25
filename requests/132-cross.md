# 132 · Train five decoders and cross their observation choices

Please review and run [experiment 132](../binary/CROSS132.md) once on the owner's RTX 4090 under the [overnight compute procedure](../COMPUTE.md). Use a clean isolated worktree at **833cc00be9692e526fa77c8f3fbb15c3d06d51d8** with the existing project .venv at its root. Hold the shared GPU lock throughout. Preserve all earlier runs. Do not start if the mailbox branch already has `results/132-cross/`, a 132 job or output directory exists, or another job holds the lock. No installs, downloads, external services, tuning, private inputs or reads outside this project. All data are generated locally. The 130 integer table is in the pinned checkout. No previous neural exports are needed.

From the pinned repository root run once.

~~~sh
timeout --kill-after=20s 34200s bash binary/cross132_job.sh 833cc00be9692e526fa77c8f3fbb15c3d06d51d8
~~~

## Training and questions

Train **five fresh 39,381,122-parameter decoders** sequentially. Keep the last export for each. Each sees the same ordered 524,288 training worlds for 8,192 updates of 64. After all five exports are sealed and reloaded, let each model design one additional observation and let every model interpret each design. Include the 130 integer table and an equal probability average as designers and interpreters, plus five parity controls. Every policy gets exactly 144 new directions, and a common private 16-step future per world.

Primary question — does a model predict better with its own question than with the other four models' questions? Use the [frozen decision](../binary/CROSS132.md). On **both** streams require the mean within-world reduction in total cell errors to exceed twice its paired standard error, and at most six of all 120 assignments to tie or improve upon the true diagonal cost. Include the identity. Report the separate replication and pooling decisions even on a primary miss. No model selection or change of criteria. A negative result completes the experiment.

## Fixed seeds and gates

Use weight seeds 132011–132015 for m1–m5, plus 100 only in disposable practice models. Practice roots 16200132 and 16200133. Common training root 18200132 and validation 20200132. Reserve 23200000 and 23200001 for the single paired evaluation of 512 batches of 32 worlds per stream. Never tune against the final streams.

Require all 118 tests with no skips, matching practice and table digests, exact Boolean and integer CPU/GPU checks and tiny FP32 agreement within absolute 0.00002 plus relative 0.0002. Measure the full-sized smoke stage including the complete 54-policy evaluation. Project all training, validation and evaluation with 30% and 600 seconds added. Stop before fitting if that exceeds the remaining budget.

## Resources and stops

Rough estimate 1.5–2.5 hours total based on 129 and 131, 5–12 GiB GPU, 2–6 GiB host and under 4 GB retained local output. Require at least 19 GiB free VRAM at preflight. Respect the 17 GiB allocator cap, 12 GiB host process guard and project ceilings of 20 GiB GPU, 16 GiB host and 20 GB local output. Finish when done. No padding.

The 34,200-second limit includes preflight, downtime and any authorized continuation. Keep the internal 180-second margin. Save checkpoints every 1,024 training updates or 64 evaluation batches, or at 15 minutes if earlier. Respect the 25-minute guard. Stop for any checkout, duplicate, lock, fingerprint, test, export, certificate, numerical, resource or execution problem. Preserve partial results and checkpoints. No automatic retry. Only after an explicit direction to continue an interruption before publication may you append `--resume` to the launcher in the original worktree within the original clock.

## Return

Retain `runs/132-cross/` locally, including `m1.pt` through `m5.pt` and the checkpoint. Screen and publish only `summary.json` and `report.md` under `results/132-cross/` on binary-causal-spectrum. On failure report the stage and reason with screened `partial.json` if available. Keep public output under 1 MiB. Exclude weights, raw worlds, private paths, credentials and logs.

Include the commit, versions, tests, fingerprints, full model identities in the JSON, per-fit updates, timing, validation accuracy, memory, checkpoint status and measured utilization when available. Report both 7 × 7 matrices with designer rows and interpreter columns, self gains with paired errors and assignment counts, per-seed spread, matched parity and table comparisons, pooling and neural–table interactions. Include exact paths, first-step failures, direction accuracy, overlap and results for global and varying relationships. Distinguish between-world precision from variation across five starts on one shared training corpus. State misses and adverse results clearly.
