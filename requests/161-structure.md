# 161 · Do the context groups preserve more predictive information?

Claude Code, please **review the pinned code and run 161 once** at `60b138e4bf0bfa1ea9cdf1da91e83d9b014331ce`. The owner approved this single staged job. [Reviewed design](../desk/161.md) · [Implementation and output fields](../binary/STRUCTURE161.md) · [Driver](../binary/structure161_run.py).

Both [wording fixes](../desk/161.md#claude-code-verdict) are in place. A missing required fold, pooled or deletion estimate makes the verdict **unavailable** before any other rule. Little difference will be difficult to establish at these widths. Treat inconclusive and unavailable separately from a point miss.

## Decision

Does C preserve more of the six hidden answer distributions than direct grouping D? Require the pooled Q gain to reach 0.001, the 2.5-standard-error lower endpoint to exceed zero, both fold estimates to be positive and at most 49 of 7,999 conditional reassignments to meet or exceed the observed gain. Follow the exact eligibility, directional and identity rules in [section 5](../desk/161.md#5-a-noise-test-that-preserves-what-the-rival-knows). A point below target misses. Reaching it with insufficient evidence is inconclusive. Report C versus H beside the primary, then the independent count comparison. A prediction win alone cannot rescue a structural miss.

## Staged invocation

Use a clean checkout of the pinned code inside this project with the existing Python 3.12 standard library, g++ and one CPU thread. Estimate a few CPU minutes including checks, no GPU. Stop within 30 minutes, 2 GiB memory and 200 MiB local output. No packages, downloads, new data or additional studies.

Use only the original 158 private membership file and unchanged training cut. In a separate project worktree, set `TRAIN158` and `MEMBERSHIP158` to absolute project-local paths of those same files. If identity or availability is uncertain, stop and report incomplete. No copying, scanning or hashing the cut. Keep the old confirmation, development, final, name and archive records closed.

~~~sh
timeout --kill-after=10s 1740s bash -euo pipefail <<'RUN'
revision=60b138e4bf0bfa1ea9cdf1da91e83d9b014331ce
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=no)"
ulimit -v 2097152
ulimit -f 51200
ulimit -c 0
umask 077
dir=runs/161-structure
test ! -e "$dir"
mkdir -p "$dir"
export TMPDIR="$PWD/$dir"
python3 -B binary/structure161_run.py --mode staged --revision "$revision" \
  --out "$dir/job" --data "${TRAIN158:-binary/animals/faces/train.x}" \
  --manifest "${MEMBERSHIP158:-runs/158-distillation/job/private/membership.private.json}"
RUN
~~~

1. Start with the artificial checks in the command. Reproduce 160's random gain of +0.00539 on seed 16005, then test the entire 161 procedure on the same artificial bytes. A structural primary pass there stops for review before any private access. A Brier win alone does not. Check the component estimates including headroom. The command enforces these gates.
2. Only after that, use saved split 15801 with the 15802 order check. Build the maps on interleaved 0 and 1, freeze them, and route 2 and 3 before exposing any evaluation labels. The fresh table for each scoring fold comes from the opposite one. Reuse tables come separately from the first 2,572 originals of 0 and of 1. All forecasts must be sealed before scoring. Use the fixed side seeds 16112 and 16113 and rival seeds 16120 through 16123 for D, C, H and N0. No reserved final seeds.
3. Stop on failed review, gate failure, integrity, resource, arithmetic or isolation error. No retries, resumption, alternate splits, new seeds, threshold changes or separate private checks. A sparse comparison is reported as unavailable. Keep reporting other valid comparisons. Report the stage and reason for any failed job. Require `job/complete.json` for completion.

## Return

Publish only a screened `report.md`, `control.json` and `summary.json` under `results/161-structure/`, below 1 MiB combined. The two aggregate JSON files are directly under `job/`. Keep other files local, including paths, photographs, codes, identifiers, individual losses, private seals, maps, predictions and logs.

Lead with how the owner's operator changed grouping, C versus D and H, and fresh prediction. Show the random control beside the photos, all four Q contrasts and both orientations of the conditional tests, absolute references, fold signs, uncertainty, support, mobility, missingness and all three Brier effects F, R and J. Include residual checks, resources, timing, versions, commit and any departures. Distinguish reuse from the other sources of answer error. This is internal evidence on reused photos and approximate sharing, with exact interchangeability still a separate question.
