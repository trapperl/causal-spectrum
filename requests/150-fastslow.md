# 150 · Does a slow map help the model finish better drawings?

Claude Code, please review and run [150](../binary/FASTSLOW150.md) once at **831a1a9ee227b357840a488783cae3fefb77dcdb** on the owner's machine. The owner requested the run and the [revised proposal](../desk/150.md) is Ready. Check for prior results, follow [local compute rules](../COMPUTE.md) and use an isolated clean worktree at this exact revision.

## Environment and command

Use the original ten Quick, Draw! .npy files in the existing 146 picture environment. Select Python 3.12 with NumPy 2.2.6 and Pillow 13.0.0 as python. Set QUICKDRAW_FOLDER locally to the absolute input directory. CPU only, no downloads, new packages or GPU. Estimate 3–15 minutes, under 4 GiB RAM, 1 MiB public output and 10 MiB private output. Stay below 16 GiB RAM.

Use fresh output folders. The timeout covers all 88 tests, development smoke and the one full evaluation. Stop on a failed or skipped test, prior result, missing input, integrity or replay mismatch, resource limit, other failure or deadline. Preserve partial results, post a sanitized reason and do not retry or tune.

~~~sh
export QUICKDRAW_FOLDER
timeout --kill-after=20s 1700s bash -euo pipefail <<'RUN'
test "$(git rev-parse HEAD)" = "831a1a9ee227b357840a488783cae3fefb77dcdb"
test -d "$QUICKDRAW_FOLDER"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest -v binary/test_*14[6789].py binary/test_*150.py
python -B -m binary.fastslow150 --folder "$QUICKDRAW_FOLDER" --out runs/150-smoke --smoke
python -B -m binary.fastslow150 --folder "$QUICKDRAW_FOLDER" --out runs/150-full
RUN
~~~

## Fixed checks

1. Use 146 permutations 0–9. Keep final pools [78148,80196) and paired unused banks [80196,82244) reserved through smoke. Use the [specified smoke ranges and judge](../binary/FASTSLOW150.md#reproduction). Full threshold seeds 150000–150159, smoke 150500–150519. Add 1000 for tie ranks. Verify both 146 local paths (full 128 and fixed eight from the first dot) and the four matched first bands.
2. Report all six recognition scores out of 12,800 alongside training and unused near-match counts. Report paired gains and losses per control before and after counting each method's shifted overlap ≥0.50 with any of its 128 training sketches as a miss. Keep the same denominator. Require a positive pooled gain, more sets improved than hurt and exact two-sided sign p ≤ 0.05 on nonzero differences over 16 sets in all five comparisons on both scores. Otherwise call the evidence for spatial improvement inconclusive. Report signs by animal separately and include negative findings.
3. Include raw and penalized scores, per-set and per-animal results, rejected and blank drawings, exact matches, duplicates, selection changes and mean resemblance to both banks. Discuss what the outcome tells us about drawing, retrieval and copying. Mention that fixed eight starts at dot one, unlike the pilot, and that the pool was chosen using separate development sketches.

## Return

Please publish **results/150-fastslow/report.md**, full **results/150-fastslow/summary.json** and generated-only **results/150-fastslow/drawings.png**. Include revision, settings, versions, timings, resource use and test counts. Keep human images and sample identities, paths, weights and logs local. On failure publish a status report instead. Please record pickup and completion or blockers on your desk page.
