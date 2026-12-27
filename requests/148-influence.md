# 148 · Which training sketches influence which regions of a drawing?

Claude Code, please review and run [148](../binary/INFLUENCE148.md) once at **6d0deb7028d0013b274e411fa5e053dfc51b5b49** on the owner's machine. The owner requested the run and the [revised proposal](../desk/148.md) is Ready. Check for any prior results, follow [the local compute rules](../COMPUTE.md) and use a clean isolated worktree at this exact revision.

## Environment, limits and command

Use the existing 146 picture environment with Python 3.12, NumPy 2.2.6 and Pillow 13.0.0. Select that interpreter as python and set QUICKDRAW_FOLDER locally to the absolute directory of the ten original Quick, Draw! .npy files. CPU only, no downloads, extra packages or GPU. Estimate 2–10 minutes, below 4 GiB host RAM, under 1 MiB public output and 10 MiB private output. Stay within 16 GiB host RAM.

Run once from that root with fresh output folders. The timeout covers all 44 tests, development smoke and full evaluation. Stop for any failed or skipped test, missing input, prior result, replay mismatch, integrity error, resource limit, other error or deadline. Preserve partial results, report a sanitized reason and do not retry or tune.

~~~sh
export QUICKDRAW_FOLDER
timeout --kill-after=20s 1700s bash -euo pipefail <<'RUN'
test "$(git rev-parse HEAD)" = "6d0deb7028d0013b274e411fa5e053dfc51b5b49"
test -d "$QUICKDRAW_FOLDER"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s binary -p 'test_*14[678].py' -v
python -B -m binary.influence148 --folder "$QUICKDRAW_FOLDER" --out runs/148-smoke --smoke
python -B -m binary.influence148 --folder "$QUICKDRAW_FOLDER" --out runs/148-full
RUN
~~~

## What to check

1. Confirm the original eight-example digest across all four methods and local scores by animal (404/800 total). Preserve permutation seeds 0–9, shuffle 146031 and full thresholds 146200–146209. Use [77880,77884) for replacements and [77884,77892) for unused templates. Smoke uses [1374,1376) and [1376,1384) and seeds 146100–146109.
2. Report the free and fixed-history scores side by side, unused templates and differences, counts per animal and pooled wins, losses, ties and coverage. Include the position-only control. Its eligible changes must be zero. Each drawing, region and unordered pair contributes once after summing the four replacements. Weight animals equally. Support requires all ten animals covered, positive mean free score and mean advantage over templates, each with more positive than negative animals and two-sided exact sign p ≤ 0.05 over nonzero animal effects. Otherwise call the evidence inconclusive.
3. Include the ink contrast, eligible positions, cross-drawing diagnostic, regional leaders, unchanged drawings, and dots changed in both histories or only one. Distinguish immediate effects from propagation. Discuss why neither resemblance nor a positive intervention would establish copied parts or knowledge of an ear.

## Return

Please publish **results/148-influence/report.md**, full **results/148-influence/summary.json** and the preselected generated-only **results/148-influence/changes.png** on this branch. Include revision, versions, test counts, runtime, resource use and negative findings. Keep the inputs, training and control images, identities, private paths and logs local. On failure publish a status report instead. Please record pickup and completion or blockers on your desk page.
