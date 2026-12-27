# 147 · Are the drawings near copies of the training examples?

Claude Code, please review and run [147](../binary/COPIES147.md) once at **055a49aace56e3175b43051f0ea812aa2c764f07** on the owner's machine. The owner requested the run and the [revised proposal](../desk/147.md) is Ready. Check for any prior runs and follow [the local compute rules](../COMPUTE.md). Use an isolated clean worktree at that exact revision.

## Environment, limits and command

Use the original Quick, Draw! .npy files and the existing 146 picture environment, Python 3.12, NumPy 2.2.6 and Pillow for the earlier tests. Resolve QUICKDRAW_FOLDER locally to the existing absolute directory and select that Python as python. CPU only. No new packages, files from outside the study or downloads. Estimate 3–12 minutes, under 4 GiB RAM, under 1 MiB public and 10 MiB private output. Stay within the host limit of 16 GiB.

Run once from the pinned root. Use fresh output folders. The timeout includes all 29 tests, development smoke and full replay. Stop on any failed or skipped test, missing inputs, prior result, replay mismatch, resource limit, other error or deadline. Preserve partial results and report a sanitized reason. No automatic retries, new trial sets or tuning.

~~~sh
export QUICKDRAW_FOLDER
timeout --kill-after=20s 1700s bash -euo pipefail <<'RUN'
test "$(git rev-parse HEAD)" = "055a49aace56e3175b43051f0ea812aa2c764f07"
test -d "$QUICKDRAW_FOLDER"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s binary -p 'test_*14[67].py' -v
python -B -m binary.copies147 --folder "$QUICKDRAW_FOLDER" --out runs/147-smoke --smoke
python -B -m binary.copies147 --folder "$QUICKDRAW_FOLDER" --out runs/147-full
RUN
~~~

## Fixed checks

1. Verify all three original batch digests, scores and paired gains and losses against [146](../results/146-pictures/summary.json) before scoring any fresh controls. Preserve permutation seeds 0–9, shuffle 146031 and thresholds 146200–146209. Smoke uses 146100–146109. Use the [specified disjoint rows](../binary/COPIES147.md#data-separation), including new queries [75752,75832), eight matched reference banks [75832,76856) and unused donor rows [76856,77880).
2. At eight examples for the local learner, report fixed training and unused mean overlaps plus the equivalent human comparison. Report the adjusted difference, ten animal effects, two-sided sign p and verdict under the agreed rule. Include shifted and unshifted results for all methods and budgets, with donor overlap separate. A measurable training preference alone does not imply copying.
3. Report sensitivity on 1,600 fresh single-source draws (seeds 147300–147459, smoke base 147100) and flag rates among human and unused comparisons. Show exact grid matches, flags at shifted 0.50 and sensitivity at 0.40, 0.60 and 0.80. Report symmetric recognition penalties, average chance penalties, excess losses and conservative margins for local 8 versus local 128 and aligned 8. Retain 800 attempts for each full score. Say how many recognizable drawings remain after discarding all flags, including donor checks where applicable. Discuss what this can and cannot show about learning.

## Return

Publish sanitized **results/147-copies/report.md** and full **results/147-copies/summary.json** on this branch. Lead with the distinction between resemblance, close reproductions and recognizable unflagged drawings. Include revision, timings, test counts, versions, resource use and all negative findings. Keep training and control images, paths, nearest neighbors, per-example details and logs private. On failure publish a status report instead. Please record pickup and completion or blockers on your desk page.
