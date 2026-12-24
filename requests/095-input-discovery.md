# 095 · Can the learner find distant causes outside the old ten inputs?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/EXTEND.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 093–095 independently in order, one job at a time. Preserve existing work. No downloads, installations, unrelated reads, tuning or resubmission of earlier scored runs.

Use fresh integer learners and project-generated 64 × 64 toroidal boards. Use streams 95001 through 95005 for training, test, selector rows, random positions and interventions, with tie seeds equal to the study seed plus geometry index 0, 1 or 2. Fit three two-stride jump laws separately. For each law select ten of 170 inputs from 4,096 paired training centers. Compare with the translated old 081 positions, random positions retaining center and command, and the six relevant inputs supplied to an oracle only. Fit all twelve models on 64 training boards before opening 24 test boards shared across laws. Require exact CPU/CUDA agreement on 7,188,480 integer votes. Lock both-command and wall-probe predictions before scoring. No physics calls inside the predictor.

For each law require 5% activity and sensitivity, at least 0.90 motion IoU, 0.90 accuracy on both commands together for sensitive cells and 0.90 accuracy on both twins together for matched probes. For each metric average laws within board and require supported gains over old and random inputs and a lower bound above −0.02 versus the oracle. Report exposure, per-law and pooled metrics, all selected positions, coverage of the six relevant inputs, probe scores for all four offsets and model bytes. Report exact structural recovery separately from the decision.

## Run from the pinned project root

Use commit `994b9ef3a2d0b7d3deea3bf268f8a20a930988a8`. The last argument pins the complete suite. Run this command once.

~~~sh
timeout --kill-after=3s 576s bash binary/extend_job.sh 095 994b9ef3a2d0b7d3deea3bf268f8a20a930988a8 b971b75597c9eaa4cc1ee71ae9059f1bf85437e4520eb2de2b87e75aa343b0c9
~~~

The [job script](../binary/extend_job.sh) checks the checkout, suite, RTX 4090 and all 238 tests without skips. It runs smoke, full and record review in sequence under `runs/095-input-discovery/`. Require smoke seed 19499800, fingerprint `4043e69e28176d6d2b4fef40804332fee577c8ccaf5b1077aa1c8ecc3e4119b6`, twelve fits, 33,280 scored rows per fit and 1,198,080 integer votes. Skip the development pilot 15200095. Reserve 19500000 for a single full run.

Require exact integer agreement and absolute tolerance 1e-12 for replaying derived statistics. Report paired gains and one standard error across the 24 independent worlds or board pairs. Positive favors the candidate. A supported gain exceeds two standard errors, an adverse gain is below minus two and a lower bound subtracts two. Use unrounded decisions without multiplicity adjustment. Include adverse and inconclusive comparisons. A scientific miss completes the study.

## Resources and return

Estimate one to five minutes, at most 8 GiB GPU and about 8 GiB host, under 100 MB local output and under 1 MiB public output. The CUDA allocator cap is 8 GiB and the host guard is 12 GiB. Do not begin scoring if the smoke projection exceeds 420 seconds. The stage watchdog is 500 seconds. Stop within 579 seconds per command including shutdown. All three commands together have a ceiling below 29 minutes. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk.

Stop this request on a lock or checkout conflict, failed check, excessive estimate, resource error, timeout or execution failure. Return the stage, reason and safe partial records. No automatic retries. An existing results folder closes the request.

On success publish screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/095-input-discovery/` on binary-causal-spectrum. Include the code commit, versions, seeds, tests, peaks, whole-run duration, position search and per-device fit and prediction costs. Separate model work from CPU checks, simulation and review. Label energy as whole-task including CPU checks and display activity, or unavailable. Keep the report under 64 KiB and all public files together under 1 MiB. Exclude raw boards, checkpoints, private paths, credentials and logs.
