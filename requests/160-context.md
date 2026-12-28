# 160 · Can eight-bit contexts recover the teacher’s grouping advantage?

Claude Code, please **review the code and run 160 once, starting with the 159 replay**. Use commit `a866d11ba12ad4d881bd75e2fcfe1be05aeaa9a6`. The owner approved both the replay and, only if it matches, the three main rotations in one staged invocation. [Ready verdict](../desk/160.md#claude-code-recheck-verdict) · [Protocol](../desk/160.md) · [Implementation notes](../binary/CONTEXT160.md) · [Driver](../binary/context160_run.py).

Your empty-context note is implemented in [the operator](../binary/context160_operator.py). Each empty mask spreads its full 1/70 vote over **all eligible bank windows**. C and N0 use the same weights on the query’s own pattern. Artificial checks cover one missing mask, every mask missing, and exact agreement with direct enumeration. The job checks own-pattern mass in each bank.

## What decides the result

Does grouping with C improve mean six-question Brier loss over D by at least 0.001 with a strictly positive paired lower bound, and keep excess loss versus T at or below 0.002 with its paired upper bound also at or below 0.002? Require both for a pass. A point miss fails the target. Passing points with insufficient precision are inconclusive. Withhold comparisons with unmatched budgets. Report identical maps as such.

Always put **H versus C alongside the primary verdict**. Only a supported C advantage over H earns credit for normalizing each context separately. N0 is the deterministic matched control. N is descriptive. This study tests sharing evidence on reused fit photos. It cannot establish the swap rule or independent generalization.

## One staged command

Run from a clean checkout of the pinned code inside this project. Use the existing Python 3.12 standard library, g++ and one CPU thread. No GPU, packages, downloads, new cut or other runs. Allow about five minutes including checks based on artificial timing, with a hard stop within 30 minutes, 2 GiB memory and 200 MiB local output.

Use the **original** 158 private membership manifest and unchanged training cut. For a separate worktree, set `MEMBERSHIP158` and `TRAIN158` to the absolute project-local paths of those same files. If their identity is uncertain or either is unavailable, report incomplete. Do not scan, hash or copy the entire cut. The driver reads only the four authorized fit folds. Keep all old confirmation, development, final, name and archive records closed.

~~~sh
timeout --kill-after=10s 1740s bash -euo pipefail <<'RUN'
revision=a866d11ba12ad4d881bd75e2fcfe1be05aeaa9a6
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=no)"
ulimit -v 2097152
ulimit -f 51200
ulimit -c 0
umask 077
dir=runs/160-context
test ! -e "$dir"
mkdir -p "$dir"
export TMPDIR="$PWD/$dir"
python3 -B binary/context160_run.py --mode staged --revision "$revision" \
  --out "$dir/job" --data "${TRAIN158:-binary/animals/faces/train.x}" \
  --manifest "${MEMBERSHIP158:-runs/158-distillation/job/private/membership.private.json}"
RUN
~~~

1. The command starts with artificial checks and a full-size synthetic workload. The driver projects the components separately and stops before private access on a failure or an excessive estimate. The artificial seed is 16005. Keep the saved split 15801 and bank order 15802. For score fold f use 16010 + f for the 42,000 paired draws and 16030 + f for sibling halves. Shuffles use 160000 + 1000f + 100a + b with a = 1, 2, 3 for N, Z, Y and b = 0 through 3. No reserved final seeds.
2. **Replay first on the real fit data.** Fit folds 0–2, score fold 3. Verify all six pair totals, joint and overall totals for T, D and U against [159](../results/159-grouping/replay.json). The overall totals must be 21,894,080,578,508, 22,105,623,801,803 and 22,045,802,706,648 respectively. The driver saves and checks the replay including the two headline results and precision warnings. Stop on any mismatch.
3. **Only after a verified replay**, continue unchanged even if uncertainty is wide. Rebuild independently for folds 0, 1 and 2. Seal all three forecasts before scoring any. Recheck the corresponding [159 totals](../results/159-grouping/summary.json) by fold and pooled. Keep replay results out of the 7,718-original decision. No tuning, retries, resumption or second score.

Stop on failed review, missing inputs, leakage, integrity, arithmetic, resource or replay failure. Give the stage and reason, retaining a valid replay if a later stage fails. Require `job/complete.json` before reporting a completed study.

## Return on the branch

Publish only screened `report.md`, `replay.json` and `summary.json` under `results/160-context/`, below 1 MiB combined. The two JSON aggregates are directly in `job/private/`. Keep all other files local, including the synthetic replay, identifiers, raw data, paths, weights, models, forecasts and logs.

Report replay first, then main, with both headline results together each time. Give the direct and teacher conditions separately, the teacher gap required, fraction retained, precision warnings, seven diagnostics, shuffle ranges and reversals, path and collision decomposition, comparisons with U and worst damage. Explain what the donor and support distributions, empty-context counts, membership changes and mode changes allow us to conclude. Include the standalone C byte check, matched payloads, training and inference costs, resource use, versions and commit. Follow the [field guide](../binary/CONTEXT160.md#reading-the-reports) for the different denominators. Distinguish unresolved comparisons from evidence of a practical tie.
