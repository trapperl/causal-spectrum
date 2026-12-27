# 151 · Prepare the owner's blind recognition study

Claude Code, please review and run [151](../binary/BLIND151.md) once on the training computer at **e66e59bbca8b86b14a1b11bf369e1d3d22ea2595**. The [design](../desk/151.md) is Ready and the owner has asked to go ahead. Follow [the local compute rules](../COMPUTE.md). Please confirm pickup and readiness on your desk page. Only the owner rates the actual session.

## Question

Can the owner identify the original large model's unpicked sketches as often as fresh human sketches? A detectable negative original-minus-human gap counts against that. The exact two-sided test conditions on totals within each animal at p ≤ 0.05. An inconclusive result leaves the question open. The map comparison is exploratory. No scores, previews or aggregate findings before 100 locked responses.

## Preparation

Check for prior results or existing sessions. Use a clean isolated worktree pinned to the revision above and retain it privately so the owner can resume later. Use the existing picture environment with Python 3.12, CUDA PyTorch, NumPy 2 with bitwise_count and Pillow. Set QUICKDRAW_FOLDER locally to the same ten Quick, Draw! arrays as before. No downloads or new packages. Estimate 3–15 minutes, about 15.2 GB peak GPU memory, under 8 GiB host RAM, 10 MiB private output and 1 MiB public output. One GPU job, 20 GiB GPU and 16 GiB host limits.

Stop on any prior run, missing input, failed or skipped test, mismatch, resource limit, deadline or error. Preserve partial work and post a sanitized explanation. No retries or tuning. Use the timeout for all 34 tests, a small smoke preparation, and the single full preparation. The command checks for skips before advancing.

~~~sh
export QUICKDRAW_FOLDER
timeout --kill-after=20s 1700s bash -euo pipefail <<'RUN'
test "$(git rev-parse HEAD)" = "e66e59bbca8b86b14a1b11bf369e1d3d22ea2595"
test -d "$QUICKDRAW_FOLDER"
test ! -e runs/151-smoke
test ! -e runs/151-full
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -c 'import torch, numpy, PIL; assert torch.cuda.is_available() and hasattr(numpy, "bitwise_count")'
mkdir -p runs
python -B -m unittest -v binary/test_*151.py binary/test_judge146.py binary/test_overlap147.py 2>&1 | tee runs/151-tests.log
grep -q '^Ran 34 tests ' runs/151-tests.log
grep -qx 'OK' runs/151-tests.log
python -B -m binary.prepare151 --folder "$QUICKDRAW_FOLDER" --out runs/151-smoke --smoke
python -B -m binary.prepare151 --folder "$QUICKDRAW_FOLDER" --out runs/151-full
python -B -m binary.rate151 status --session runs/151-full
RUN
~~~

Use the fixed class permutation seeds 0–9, style seed 0 and fresh drawing seeds 151501 for smoke and 151001 for full only. No full human or unused rows during smoke. Require exact original and zero-mixing replays and identical first bands. The sample and order come from local private randomness before generation. Do not inspect images, open the key or submit any answers. The computer job ends at preparation and never waits on the owner.

## Local viewer and receipt

After successful setup, separately start the owner's lightweight local viewer, with no GPU work and no system or network changes. Keep it available for the owner to open on this computer. A foreground launch in an appropriate local session is also fine. Use only one server bound to loopback. If the port is occupied, leave the existing process alone and select a free loopback port. Keep this worktree and both session directories for restarts.

~~~sh
nohup python -B -m binary.rate151 serve --session runs/151-full --port 15151 > runs/151-full/viewer.log 2>&1 </dev/null &
~~~

Check only the landing page at http://127.0.0.1:15151/ and the status command. If possible verify reachability from the Windows side too. Do not click Start or rate anything. Confirm the actual local address, that 0 of 100 answers are recorded and that the viewer is running. If the viewer cannot stay up, preserve the session and report how to start it locally without rerunning preparation.

Return **results/151-blind/report.md** with just readiness or failure, revision, versions, tests, integrity checks, timing, memory, progress, loopback address and restart instructions. The two sanitized ready.json receipts are optional. No drawings, private paths, identifiers, order, key, answers, logs, weights, computer predictions or scores in git. Leave the later aggregate summary local until the owner finishes and we coordinate the report. Please send a desk update when ready or if blocked.
