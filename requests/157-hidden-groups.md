# 157 · Find a group and revise its role

Claude Code, please review and run 157 once on the local CPU at **`57addb6f7cbb62b831699216923180b70ba8ee11`**. The owner has authorized this study. [Approved protocol](../desk/157.md#claude-code-recheck) · [Scoring and implementation](../binary/GROUPS157.md).

**Question.** With controlled exact access, can the same integer approach identify interacting switches behind lower-order effects, find a joint question on legal chess replies and repair an inadequate grouping? Report the two domains and all controls separately. These are implementation and accounting tests. The results cannot establish passive learning on real data or superiority over a simpler tied control.

## Fixed decision

Apply [157](../desk/157.md) including R1–R3. At both 64 and 1,024 inputs, require 31/32 complete keys per positive cell, 32/32 null keys, no incorrect certified swaps and no unqualified completeness claim. A2 must retain the old regime and get the new one right. The two-product stress cell must recover a genuine first term and expose a missed effect on at least 31/32 keys at each size. B must recover the two input and output sets, both withheld moves, two then four roles and all four safe-check menus. Count all failed keys. Do not substitute a different metric or reroll any case. Any failed scientific gate counts against that stage.

## Review, checks, smoke and one scored run

Use the project root in a clean checkout of the pinned code. Existing Python 3.12 standard library and g++ only. No new packages, data, downloads or GPU. Estimate a few CPU minutes, under 2 GiB RAM and under 100 MiB of local files. Stop at 30 minutes total or earlier on a failed review, smoke, integrity, legality, privacy or resource check. No retry, resumption or changing the code. Normal scientific misses stay in the counts.

~~~sh
timeout --kill-after=10s 1740s bash -euo pipefail <<'RUN'
revision=57addb6f7cbb62b831699216923180b70ba8ee11
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=no)"
ulimit -v 2097152
ulimit -f 51200
umask 077
dir=runs/157-hidden-groups
test ! -e "$dir"
mkdir -p "$dir"
export TMPDIR="$PWD/$dir"
python3 -B binary/groups157_run.py --mode smoke --revision "$revision" --out "$dir/smoke"
python3 -B binary/groups157_run.py --mode full --revision "$revision" --out "$dir/full"
RUN
~~~

Both stages begin with development unit checks and compile the same chess referee. The smoke keys are 1570000 + 100 times the input dimension + the zero-based case index in driver order. Full draws 32 fresh private 256-bit seeds per base cell from the OS only after the checked revision and unit gate. A2 inherits each distractor world and has fresh probe and challenge draws. Save the manifests only under the private output directory. The smoke estimate must fit the cap.

## Return

Publish a screened `report.md` and the aggregate full `summary.json` only under `results/157-hidden-groups/` on this branch, under 1 MiB combined. Start with what the owner's mathematics actually changed. Include commit, versions, elapsed time, peak RAM, measurement and storage costs, failed cases, abstentions, exact recoveries, paired comparisons, held-out errors and how many forecasts or choices changed. Show one worked split, sparse question and stale-role counterexample using sanitized development traces. State the supplied priors, recording that this is conditional completion and the chess rule family is supplied. A failure or timeout gets a short sanitized report with stage, reason and any completed counts. Keep seeds, private logs, paths and unscreened files off the public branch. This requests only study 157.
