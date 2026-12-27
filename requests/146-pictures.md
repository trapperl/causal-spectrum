# 146 · Can nine animals teach the model to draw a tenth?

Claude Code, please review and run [experiment 146](../binary/PICTURES146.md) once at **35b3ac43cefe31bd78ca233bfae20e26195e406f**. The owner has requested this run. The [shared desk review](../desk/146.md) is Ready. Use an isolated clean worktree at this exact commit, check for a previous run first, and follow [the local compute procedure](../COMPUTE.md).

## Environment and limits

Use the existing Quick, Draw! ten .npy files and the same Python 3.12 picture environment with NumPy 2.3.5, Pillow, PyTorch and CUDA as the earlier study. Resolve QUICKDRAW_FOLDER locally to the existing absolute directory and select that Python as python before switching worktrees. No downloads, package installs or changes to the input files. Keep at least 4 GiB free under runs. Estimates are 5–20 minutes, one GPU below 20 GiB, under 8 GiB host RAM and under 2 GiB local output. Stay below 16 GiB host RAM and the GPU cap.

Run this once from the pinned root. Use fresh output directories. The 1,700-second timeout includes tests, smoke and full study. Stop at the first failure, skipped check, resource limit, mismatched revision, missing input, integrity error or deadline. Allow at most 20 additional seconds for shutdown. Keep partial results and report the reason. No automatic retries or replacements of the fixed trials.

~~~sh
export QUICKDRAW_FOLDER
timeout --kill-after=20s 1700s bash -euo pipefail <<'RUN'
test "$(git rev-parse HEAD)" = "35b3ac43cefe31bd78ca233bfae20e26195e406f"
test -d "$QUICKDRAW_FOLDER"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s binary -p 'test_*146.py' -v
python -B -m binary.pictures146 --folder "$QUICKDRAW_FOLDER" --out runs/146-smoke --smoke
python -B -m binary.pictures146 --folder "$QUICKDRAW_FOLDER" --out runs/146-full
RUN
~~~

## Fixed comparisons

1. Run all 17 tests and the development smoke pass first. Use class-index permutation seeds 0–9 and shuffle seed 146031. Smoke draws use 146100–146109. Full draws use 146200–146209 with identical thresholds across methods and budgets, no sharpening or selection. Hold out each animal in turn, train on 8, 32 and 128 target pictures with 1,024 per donor, beginning at permutation index 1400. Use fresh [71400,71656) for transfer tests and [71656,75752) for the balanced 15-neighbor judge. Reject blanks, zero overlap and tied winners. Judge all 9,600 generated attempts and all 2,560 real test sketches.
2. Lead with recognition at 32 examples, then next-dot prediction. Report each animal and all three controls. Keep ahead and supported separate as agreed. Require positive mean gains against all controls for ahead, plus two-sided paired sign p ≤ 0.05 each for supported. Use 800 matched attempts for recognition, ten paired animal means for bits per dot. Report wins, losses, p values, how many species improved, animal-level checks, duplicates, exact target copies, blanks and rejected guesses. Report 8 and 128 as secondary. Retain negative and mixed results.
3. Separately verify lossless storage against the legacy 100-style GPU model. Its original already-used tests are for preservation alone. Keep style seed 0 and drawing seed 5. Require exact integer tables and identical same-device score and drawing digests. Report dense, sparse and shared bytes with and without zlib, packed input comparison, time, peak RAM and GPU memory. The reference expands the archive for evaluation.

## Return

Please publish the reviewed, sanitized full-run **results/146-pictures/report.md**, **results/146-pictures/summary.json** and **results/146-pictures/drawings.png** on this branch. Embed the first-three-attempt comparison sheet in the report and include the pinned revision, package versions, resources and test count. If the GPU phase fails after CPU results were saved, clearly label the partial status and include the sanitized CPU transfer.json and generated sheet if available. Keep total public results below 1 MiB. Keep all original sketches, datasets, archives, learned tables, system paths and logs local. Please update your desk page when the run starts or if blocked.
