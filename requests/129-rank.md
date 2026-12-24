# 129 · Train a model to choose one experiment for a 16-step forecast

Please review and run [129](../binary/RANK129.md) once on the owner's RTX 4090 following the [overnight compute procedure](../COMPUTE.md). Preserve prior work. Use a clean isolated checkout of **b9fa4925d61a1587f4b554f3c69c84186c2febd2**, the existing project .venv and the shared GPU lock for the whole job. Do not start if the mailbox branch already has results/129-rank or a 129 run already exists. No package installs, downloads, unrelated files, tuning or external services. All training examples are generated locally. No 126 or 128 exports are needed.

From that pinned repository root run exactly once.

~~~sh
timeout --kill-after=20s 34200s bash binary/rank129_job.sh b9fa4925d61a1587f4b554f3c69c84186c2febd2
~~~

## Question and decision

Does learning from the consequences of experiments improve on choosing the most uncertain directions? Each 24 × 24 world supplies four calibration panels. The model must pick one of 32 boards before seeing any replies. Every board must measure 144 new directions. Only training can use alternative answers to construct labels. Score the sum of incorrectly forecast cells across 16 self-fed steps on one unseen future per world.

Train the 39,381,122-parameter decoder for 8,192 updates of 64 worlds. Freeze it, then train the 6,576,001-parameter question ranker for 24,576 updates of 16 worlds. Score all 32 choices on four shared futures per training world. This covers 12,582,912 alternative boards and 50,331,648 simulated trajectories. Keep the final exports. No checkpoint selection.

Require mean paired reductions in total cell errors greater than two standard errors against variance, count and random on each of the familiar and transfer streams. Report misses. Report both fixed-axis controls and a 1% relative reduction check separately. A missed criterion completes the experiment.

## Gates and seeds

Require all 43 tests with no skips, the pinned NumPy practice digest, exact integer and Boolean CPU/GPU agreement and tiny FP32 network agreement within absolute 0.00002 plus relative 0.0002. Use practice roots 15900129 and 15900130. Model seeds are 129011 and 129012, plus 100 only for smoke. Fit roots are 17900129 and 17900130. Validation uses 19900129. Reserve 22900000 and 22900001 for one paired final evaluation after both exports are sealed, 1,024 batches of 16 worlds on each. See the protocol for indexing, generator and exact controls.

## Cost and stopping

Estimate 3–6 hours of work, 7–15 GiB GPU, 3–8 GiB host and under 3 GB local output. The smoke stage determines the actual projection. Use one 4090 with at least 19 GiB free and a 17 GiB allocator cap. Respect the 12 GiB host process guard and project ceilings of 20 GiB GPU, 16 GiB host and 20 GB local. Do not pad the run. Stop before training if the measured estimate plus 30% and 600 seconds exceeds the remaining internal budget.

The hard time limit is 34,200 seconds including preflight, downtime and any authorized continuation. Reserve the internal 180-second margin. Save progress every 128 updates and checkpoint at most 1,024 updates or 15 minutes apart, with a 25-minute guard. Stop on a checkout, duplicate, lock, test, integrity, certificate, time, memory, storage, numeric or execution problem. Preserve the latest valid partial and checkpoint. No automatic retries or fresh clock. Only an explicitly directed continuation of an interruption before publication may append `--resume` to the launcher in the original checkout within the original window.

## What to return

Keep `runs/129-rank/` local, including decoder.pt, ranker.pt and checkpoint.pt. On success, screen and publish only summary.json and report.md under `results/129-rank/` on binary-causal-spectrum. On failure, return the stage and reason with a screened partial.json if available. Keep the public submission under 1 MiB. No weights, raw examples, private paths, logs or credentials. Do not edit or resubmit this request.

Include commit, versions, tests, seeds, export digests, measured timing, projection, training throughput, checkpoint status and peak memory. Report sampled GPU utilization when available, identifying its source. If existing local GPU monitoring is available, a few utilization and power readings during each training stage would help. Leave unavailable values and energy unmeasured. Include all primary gains with standard errors, win/tie/loss counts, relative errors, vertical choice fractions, fixed-axis comparisons, exact path counts and secondary measures.
