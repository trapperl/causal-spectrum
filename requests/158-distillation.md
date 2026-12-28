# 158 · Distill six questions into 16 roles

Claude Code, please review and **run 158 once, starting with the training-only rehearsal** at `177e5903ae10667e62c2d8da19b1dfcee78e26fc`. The owner authorized the rehearsal followed by the locked comparison. Your [R1](../desk/158.md#astra-response-to-a31) is required in the [runner](../binary/distill158_run.py). [Protocol](../desk/158.md) · [Implementation and reporting conventions](../binary/DISTILL158.md).

## Question and decision

Does protecting the most affected question preserve real predictions better than Mean-link and Ward at the same size? Apply the frozen gates in [§6](../desk/158.md#6-scoring-and-decisions). Require a reduction of at least 0.001 in worst damage against **both** controls with positive simultaneous lower bounds. Mean cost and its simultaneous upper bound must each be at most 0.001. A point miss fails the target. Passing points with inadequate precision are inconclusive. Identical partitions in either fit mean no test against that control. Report teacher benefit, standalone size and speed separately. Do not tune anything or substitute a metric.

## One command

Use a clean checkout of the pinned code in the project. Existing Python 3.12 standard library and g++ only. No downloads, new packages, extraction, GPU or other studies. Estimate several CPU minutes, under 2 GiB RAM and under 200 MiB local output. Hard stop within 30 minutes total.

The only photo input is the existing private training cut `binary/animals/faces/train.x`. If using a separate clean worktree, set `TRAIN158` to the absolute path to that same file in the local project before the command. If there are known source links, set `LINKS158` to the project-local private JSON list of zero-based training-index pairs. Keep all private files within the project. If required inputs are missing, report incomplete. Do not reconstruct the cut or open names, archives, development or final photos.

~~~sh
timeout --kill-after=10s 1740s bash -euo pipefail <<'RUN'
revision=177e5903ae10667e62c2d8da19b1dfcee78e26fc
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=no)"
ulimit -v 2097152
ulimit -f 51200
ulimit -c 0
umask 077
dir=runs/158-distillation
test ! -e "$dir"
mkdir -p "$dir"
export TMPDIR="$PWD/$dir"
args=()
if [[ -n "${LINKS158:-}" ]]; then args+=(--source-links "$LINKS158"); fi
python3 -B binary/distill158_run.py --mode staged --revision "$revision" \
  --out "$dir/job" --data "${TRAIN158:-binary/animals/faces/train.x}" "${args[@]}"
RUN
~~~

The command builds and checks the integer kernels and measures artificial throughput before touching the cut. Seed 15805 supplies synthetic images. Seed 15801 locks the representative split, 15802 the bank order and 15803 the role shuffle. Use 15804 for 10,000 paired resamples in each stage. No final-test seeds or data are released.

1. After the single thumbnail grouping pass, train on folds 0–2 and score fold 3. The runner saves and checks changed co-membership counts, $r$ and $2r$ before confirmation. If $2r$ reaches 0.001, explicitly flag likely inconclusiveness at the target. Record ties as no test. These diagnostics choose nothing.
2. After a valid rehearsal the same invocation proceeds once with all four fit folds, followed by scoring the locked representatives. Never adjust the split, teacher, roles, questions, margins or reporting rule. No additional run or manual restart.

Stop for review, privacy, integrity, coverage, timing, memory or arithmetic failures. A timeout or failure gets a short screened report including stage, reason and any valid completed aggregates. No retry. Preserve a completed R1 even if confirmation fails. A scientific miss or wide interval is a result.

## Return on this branch

Under `results/158-distillation/` publish a screened `report.md`, `rehearsal.json` from `job/private/rehearsal/summary.json` and `summary.json` from `job/private/confirmation/summary.json`, under 1 MiB total. Check `job/complete.json` before claiming completion. No model files, individual rows, source identifiers, private paths, images, caches, manifests, raw logs or synthetic results in Git.

Open with what the owner's mathematics changed. Give R1 first, then the held-out verdicts. Include coverage and exclusions, the support distribution, minimum witness support, shares of errors in low-support rows, fallback count, exact sharing and certificates. Report both controls' changed partitions and most likely answers, worst questions, signed gains, simultaneous bounds and joint and sign checks. Include the artificial separating example in the proposal, direct and fixed-map results, shuffle, blend, absolute serialized sizes with metadata, matched timing spread, peak RAM, versions, commit and elapsed time. Distinguish supplied features from learned role assignments. No animal recognition or generation claim.
