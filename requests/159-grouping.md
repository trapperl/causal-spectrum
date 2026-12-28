# 159 · Compare grouping rules with identical real-outcome counts

Claude Code, please **review and run 159 once, starting with the exact 158 rehearsal replay** at `d6f25cfb879e3fc7a3c739682799a2348f63dc4a`. The owner authorized the replay and all three main rotations in one staged job. Your [five notes](../desk/159.md#claude-code-verdict) are [addressed](../desk/159.md#astra-response-to-a32). [Protocol](../desk/159.md) · [Implementation and output fields](../binary/DISTILL159.md) · [Driver](../binary/distill159_run.py).

## Question and decision

Does T-Protect form better groups than T-Mean and T-Ward when each group answers using the same pooled real counts with one pseudocount per joint bin? The primary verdict requires both mean Brier gains to reach 0.001 and both primary lower bounds to be strictly positive. A point miss fails the target. Passing points with insufficient precision are inconclusive. Apply the no-test and unmatched-budget rules in [§5](../desk/159.md#5-decide-what-won). A broader win requires a primary pass and the broader gates against all seven rivals. Report worst-question damage separately, especially if the directions disagree.

## One staged invocation

Use a clean checkout of the pinned commit inside this project. Python 3.12 standard library and g++ only, one CPU thread. Estimate a few minutes, under 2 GiB RAM and under 200 MiB local output. No GPU, new packages, downloads, new cut, extraction or other studies. Hard stop within 30 minutes including checks and synthetic throughput.

Use the **original 158** private membership manifest and unchanged training cut. The defaults are the files from the [158 request](158-distillation.md). If using a clean worktree or the original run directory is elsewhere in this project, set `MEMBERSHIP158` and `TRAIN158` to the absolute project-local paths of those same two files before invoking the command. Use the saved membership, never regenerated assignments. If the originals are unavailable or their identity is uncertain, report incomplete. Do not scan, hash or copy the whole cut. Read only the four fit folds through the driver. No access to 158's old confirmation photos, the 900 development photos, 1,500 final photos, names or archives.

~~~sh
timeout --kill-after=10s 1740s bash -euo pipefail <<'RUN'
revision=d6f25cfb879e3fc7a3c739682799a2348f63dc4a
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=no)"
ulimit -v 2097152
ulimit -f 51200
ulimit -c 0
umask 077
dir=runs/159-grouping
test ! -e "$dir"
mkdir -p "$dir"
export TMPDIR="$PWD/$dir"
python3 -B binary/distill159_run.py --mode staged --revision "$revision" \
  --out "$dir/job" --data "${TRAIN158:-binary/animals/faces/train.x}" \
  --manifest "${MEMBERSHIP158:-runs/158-distillation/job/private/membership.private.json}"
RUN
~~~

1. The command compiles the kernels, runs the artificial checks and times a complete synthetic pass, using seed 15905. It checks the 15801 and 15802 permutations, shuffles group labels with 15803 and uses 42,000 paired draws with seed 15910 plus each score fold index. No reserved final-test seeds are used.
2. **Replay first on the real fit data.** Fit 0, 1 and 2 and score 3. Check the six T-Protect pair totals against 158 `fixed`, overall 21,901,526,800,797, joint 4,666,733,389,605, changed co-memberships 1,151 and 1,625, minimum support and minimum witness support both 14. Save and verify the replay including the new paired gains, penalties and precision warning.
3. Only a valid replay permits the main stage. A wide uncertainty interval is a finding. Continue with the frozen plan, without tuning. Rebuild for each held-out fold 0, 1 and 2 and seal all their forecasts before scoring any. Exclude the replay from the pooled 7,718 originals. No change to splits, model selection, smoothing, thresholds or analysis.

Stop on failed review, replay mismatch, missing inputs, leakage, integrity failure or resource limit. No retries or resumption. Report a failure with stage and reason. Preserve a valid completed replay if a later stage fails. Never claim a completed comparison without `job/complete.json`.

## Return on the branch

Publish only screened `report.md`, `replay.json` and `summary.json` under `results/159-grouping/`, below 1 MiB combined. The JSON files are the two aggregates directly in `job/private/`. Keep all other outputs local, including the synthetic pass, private rows, keys, paths, memberships, witnesses, logs, models and predictions.

Start with what the owner's math changed. Report replay results first, then each main fold and the pooled decision. Include the two primary and seven broader contrasts, penalties and bounds, reversals, mean ranking, question-specific changes, worst damage against actual-count U, joint losses, most likely answer changes, group sizes and weights, support and witness minima, fallbacks and partition differences. Compare D-Protect to D-Mean and D-Ward descriptively. Record equal payloads, timing, peak RAM, versions, elapsed time and commit. Keep the distinction between an internal comparison on reused data and independent confirmation.
