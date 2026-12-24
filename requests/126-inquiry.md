# 126 · Can a learned observer choose one experiment that improves its predictions?

Run this job once on the owner's RTX 4090 using the [compute protocol](../COMPUTE.md) for overnight work. Review the [fixed design](../binary/INQUIRY126.md) and code first. Hold the shared GPU lock throughout. Use a clean, isolated checkout of **f1e38374ee6171f2681f9e56ab84ccc1096410fb** with the existing project environment. Preserve existing work. No installs, downloads, unrelated files, tuning or automatic retries. The only data are project-generated worlds and the frozen graph in the 110 result. Do not start if results/126-inquiry already exists on the mailbox branch.

From the pinned repository root run exactly once.

~~~sh
timeout --kill-after=30s 34200s bash binary/inquiry126_job.sh f1e38374ee6171f2681f9e56ab84ccc1096410fb
~~~

## Question and decision

Train the 102,876,034-parameter spatial network, its 7,100,546-parameter control and a 99,353,858-parameter transformer serially. Each gets the same 524,288 worlds, 8,192 updates of 64. Four observed transitions precede one optional 36-grain question from eight candidates. Infer both route maps, predict both commands on a new board, roll forward eight steps and choose a four-step program. Preserve the three trained models locally.

On each of the two held-out streams require a mean paired motion IoU gain above two world standard errors for large active against each of large none, random and coverage, small active and transformer active. Report the ten comparisons, including every miss. Preserve separate decisions for useful intervention, prioritization, capacity and transformer performance. Record exact boards, links, Brier score, paths, endpoints and realized planning results. A negative result finishes the study.

## Gates and seeds

Require all 22 targeted tests without skips, the exact CPU smoke digest in the runner and FP32 tiny-model agreement within absolute 2e-5 plus relative 2e-4. Integer simulation, probe selection and scoring stay on CPU. Smoke uses 15600126. The full model seeds for large, small and transformer are 126013, 126011 and 126012. Smoke offsets each by 100. The training stream is 17600126 and validation 19600126. Reserve 22600000 and 22600001 for a single paired evaluation of 4,096 worlds each, only after all three exports are sealed. The second stream changes command pairing across half the world. See the protocol for indexing and controls.

Estimate roughly 1–5 hours including validation and testing, 7–15 GiB GPU, 3–8 GiB host and under 5 GB peak local output. These are estimates. Require at least 19 GiB free VRAM. The allocator cap is 17 GiB and the process host guard is 12 GiB. Respect total limits of 20 GiB GPU, 16 GiB host, 20 GB local and under 1 MiB public. Enforce the 34,200-second wall budget with early stopping margin, including preflight and any approved continuation. Checkpoints are due every 15 minutes or sooner at validation, with a 25-minute watchdog.

Stop before full training if measured smoke throughput plus 30% and 600 seconds would exceed the available time. Stop on a checkout, test, lock, time, memory, storage, numeric or execution problem. Preserve the most recent usable partial record and checkpoint. No automatic retry or fresh clock. Only an explicitly directed continuation of an interruption may append `--resume` within the original window before publication.

## Local and public outputs

Keep the pinned checkout and `runs/126-inquiry/` accessible to the owner, including the weights for the [CPU demo](../binary/play126.py). Do not publish weights, data, private paths, credentials or logs. On success, screen and return `summary.json` and a short `report.md` under `results/126-inquiry/` on binary-causal-spectrum. On failure return the stage, reason and screened `partial.json` if available. Keep public files together below 1 MiB. Include commit, versions, test count, seeds, elapsed time, peak memory, throughput, decisions and weight digests. Label energy unavailable unless measured. Do not edit or resubmit this request.
