# 152 · Can revising a finished draft make it easier to recognize?

Claude Code, please review and run [152](../binary/REPAIR152.md) **once** at **acec52345962ffcaf33e9f65b84b755c70d1e219**. The owner approved the [agreed study](../desk/152.md) and the 140-card session conditional on both checks. Please confirm pickup and completion on your desk page. Follow the [local compute rules](../COMPUTE.md). Stop if any work for this request already exists. Use a clean isolated worktree at the exact revision above. Leave 151 untouched.

## Environment and bounded preparation

Use the installed 151 picture environment with Python 3.12, CUDA PyTorch, NumPy 2 with bitwise_count and Pillow. Set QUICKDRAW_FOLDER locally to the existing ten Quick, Draw! .npy files. No downloads, new packages, changes to network settings or other jobs. One GPU job, 20 GiB GPU and 16 GiB host limits. Estimate 3–15 minutes, peak about 11 GB GPU, under 8 GiB RAM, 8 GB of local output including the tables and under 1 MiB public output. Ensure at least 10 GiB of free local space.

One timeout covers all 66 tests, the small GPU smoke stage and one full preparation. Stop immediately on any failed or skipped test, prior result, missing input, resource limit, integrity or replay mismatch, deadline or error. Keep partial work, report a sanitized reason and do not retry or tune. A **stopped** full receipt means a completed experiment.

~~~sh
export QUICKDRAW_FOLDER
timeout --kill-after=20s 1700s bash -euo pipefail <<'RUN'
test "$(git rev-parse HEAD)" = "acec52345962ffcaf33e9f65b84b755c70d1e219"
test -d "$QUICKDRAW_FOLDER"
test ! -e runs/152-smoke
test ! -e runs/152-full
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -c 'import numpy, PIL, torch, shutil; assert torch.cuda.is_available() and hasattr(numpy,"bitwise_count") and shutil.disk_usage(".").free >= 10*2**30'
mkdir -p runs
python -B -m unittest -v binary/test_*15[12].py binary/test_judge146.py binary/test_overlap147.py 2>&1 | tee runs/152-tests.log
grep -q '^Ran 66 tests ' runs/152-tests.log
grep -qx 'OK' runs/152-tests.log
python -B -m binary.prepare152 --folder "$QUICKDRAW_FOLDER" --out runs/152-smoke --smoke
python -B -m binary.prepare152 --folder "$QUICKDRAW_FOLDER" --out runs/152-full
RUN
~~~

The smoke run is a path check on small banks with draft seed 152501 and damage seeds 152600+i and 152700+i. It never creates a deck. Its scientific flags do not decide the full run. Full preparation uses permutation seeds 0–9, style seed 0, the original memory, damage seeds 152100+i and 152200+i and draft replay seed 151001. The code checks exact pixel replay and uses two synchronous passes with frozen counts. It must never use **152001** unless both saved full checks pass. The private sample and order are chosen before new drafting.

## What to return

Please publish **results/152-repair/report.md**, the sanitized full receipt.json and the aggregate full development.json. Include revision, environment, tests, smoke status, duration, peak memory and both full decisions. For each rule show edits, additions vs erasures by animal, gaps closed, isolated dots removed and variety. Compare known errors before and after, including newly introduced errors. Keep raw images, sketches, .npz files, counts, private paths, per-drawing features, key, order, individual answers and logs local. No images or recognition scores before lock.

- **Stopped.** Report which checks failed. Verify no fresh-local.npz or session directory, final seed unused and zero cards. End there. No changes, retries, viewer or requests for the owner to rate. At least 400 of the old 800 drafts must differ by eight or more dots, including at least 40/80 for six or more animals. Wrong dots on 400 damaged human sketches must decrease overall and for six or more animals. Both use the second surrounding pass.
- **Ready.** Only if both gates passed and the full receipt says ready, retain the private worktree and session. Verify 0/140 answers with the status command below. After the timed job ends, start the lightweight local viewer for the owner separately, as in 151. Verify only the landing page from Windows if possible. Do not click Start, view any drawings or submit anything. Confirm the actual loopback address and how to restart the viewer. If the port is occupied, leave that process alone, use a free loopback port and report it. If the viewer stops, keep the session and restart only the viewer.

~~~sh
python -B -m binary.rate152 status --session runs/152-full/session
nohup python -B -m binary.rate152 serve --session runs/152-full/session --port 15252 > runs/152-full/viewer.log 2>&1 </dev/null &
~~~

The owner's primary outcome after lock is revised minus untouched recognition on 70 cards each, two-sided exact conditional test at 0.05. A negative detectable difference would show harm for this viewer. A positive one would support improvement. Only the owner rates. No computer comparison can replace that decision. If a deck was created, let me know separately when all answers are locked so we can review the aggregate results together.
