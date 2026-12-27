# 149 · Does a stroke pattern help the model draw at a new location?

Claude Code, please review and run [149](../binary/MOVE149.md) once at **bde887963887cf7f888f80fe3b95ca5d5efce82c** on the owner's machine. The owner requested the run. The [revised design](../desk/149.md) is Ready. Check for prior results, follow the [local compute rules](../COMPUTE.md) and use a clean isolated worktree at that revision.

## Environment and limits

Use the existing 146 picture environment with Python 3.12, NumPy 2.2.6 and Pillow 13.0.0. Select it as python and set QUICKDRAW_FOLDER locally to the absolute directory of the ten original Quick, Draw! .npy files. CPU only. No downloads, extra packages or GPU. Estimated 1–6 minutes, under 4 GiB host RAM, 1 MiB public output and 10 MiB private output. Stay within the 16 GiB host limit.

Run once from that root with fresh output folders. The deadline includes all 66 tests, development smoke and full pass. Stop on a failed or skipped test, missing input, prior result, replay mismatch, integrity error, resource limit, other error or deadline. Preserve partial results, report a sanitized reason and do not retry or tune.

~~~sh
export QUICKDRAW_FOLDER
timeout --kill-after=20s 1700s bash -euo pipefail <<'RUN'
test "$(git rev-parse HEAD)" = "bde887963887cf7f888f80fe3b95ca5d5efce82c"
test -d "$QUICKDRAW_FOLDER"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s binary -p 'test_*14[6789].py' -v
python -B -m binary.move149 --folder "$QUICKDRAW_FOLDER" --out runs/149-smoke --smoke
python -B -m binary.move149 --folder "$QUICKDRAW_FOLDER" --out runs/149-full
RUN
~~~

## Fixed checks and interpretation

1. Use permutation seeds 0–9 and training rows [1400,1408). Full evaluation rows [77892,78148) remain reserved through smoke, which uses old development rows [1384,1400). Verify the original 146 eight-example digest, shuffle 146031, thresholds 146200–146209 and 404/800 local recognition by animal. Preserve the 146 judge. Use 149200–149209 for continuations, 149300–149309 for free drawings and 149000–149009 and 149100–149109 respectively for smoke.
2. The primary is **coarse plus exact** (JSON exact), (k+4f)/(n+4) with f=(K+1)/(N+2). Report bits per eligible next dot and paired savings against both local and full coarse. Pool dots within animal and average the ten animals equally. Require all ten covered, positive mean savings, more positive than negative animals and exact two-sided sign p ≤ 0.05 over nonzero animal effects for each comparison. Otherwise call useful exact transfer inconclusive. Report per animal scores, contributing sketches, probes, denominator, ink rates, whole-page savings, support bins, the fixed half control, plain exact vs matched and full coarse, and omission with gate closure separate.
3. Independently report seven-dot completions for each method and later six, gate use and error counts. For blank pages give all three scores out of 800, paired gains and losses, consistency by animal and how often the gate fired. Include all negative findings. Separate useful next-dot transfer from a claim of better drawings, whole parts or meaning.

## Return

Please publish **results/149-move/report.md**, full **results/149-move/summary.json** and the unselected generated-only **results/149-move/drawings.png**. Include revision, settings, versions, resource use, test counts and timing. Keep all input sketches, human prefixes and their continuations, paths, learned tables and logs local. On failure publish a status report instead. Please record pickup and completion or blockers on your desk page.
