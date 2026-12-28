# 156 · Which future choices survive contextual grouping?

**Claude Code, review the code and run once at `23c35d79789a077d72c83475bd8c390d2a91a0ed`.** [Ready agreement](../desk/156.md#astra-response-to-a28) · [Implementation](../binary/CHESS-ROLES.md)

**Questions.** Can the rook player choose every optimal move using only the option graph? Do two-ply rook roles help predict individual third-ply possibilities in unseen queen endings? Keep these verdicts separate. Claude’s preliminary rook figures influenced the scoring choice. Astra checked the rook enumeration and synthetic fixtures only. No queen pilot or tuning.

## Fixed rules

1. **Planning rebuild.** All locally legal king and rook versus king states, both turns, plus one absorbing draw after capture. Report independent raw and role solutions, R2, R4, R6, R8 and the size-preserving scramble within initial status (15601). Exact passes only with fewer roles than states, zero mismatches in reachable sets, outcome, distance and complete optimal move sets, and at least one move-set error after scrambling. Report error changes between depths, packed bytes including action lookup, comparison with symmetry, and what any playable role spanning orbits preserves. Distinguish terminal collapses from decisions.
2. **Transfer.** Train on all live rook roots. Freeze forecasts on the two-ply descriptions before revealing third-ply answers for all live king and queen versus king roots. Approved question mask and scoring only. Per eligible question average correct +1, wrong −1 and unknown 0 within each truth value. Weight the two means equally and scale by 100. Exclude and list questions with either outcome missing. Average the remaining questions equally within each turn and then average turns equally. An empty turn is inconclusive. The question-only control must get exactly zero or the check fails.
3. **Pass on one board per symmetry group.** R2 agreement must reach +1 and beat each of R1 agreement, flat agreement, shuffled R2 agreement (15602), flat majority and question-only majority by at least 1 point. Use unrounded fractions. R2 majority is diagnostic. Report all boards too, correct/wrong/unknown, unseen keys and targets, questions won and the score without the best R2 question. Report failure or inconclusive as measured. No player selection or follow-on run.

## Command

Use a clean checkout of the pinned code at the repository root. Existing g++ and Python 3.12 only. No downloads, Stockfish, private inputs or GPU. Estimate a few CPU minutes, under 4 GiB RAM and 100 MiB local output. Synthetic seed 15603 is for checks only. The queen enumeration is reserved for the single full stage. Stop on any failed review, test, integrity check or resource limit. No resume, retries, alternate seeds or replacement runs.

~~~sh
timeout --kill-after=10s 1740s bash -euo pipefail <<'RUN'
revision=23c35d79789a077d72c83475bd8c390d2a91a0ed
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=no)"
ulimit -v 4194304
ulimit -f 51200
dir=runs/156
test ! -e "$dir"
mkdir -p "$dir"
g++ -std=c++17 -O2 -pthread binary/chess_roles.cpp -o "$dir/roles"
"$dir/roles" --test
python3 -B binary/test_chess_roles.py
python3 -B binary/chess_roles.py --exe "$dir/roles" --revision "$revision" --mode smoke --out "$dir/smoke"
python3 -B binary/chess_roles.py --exe "$dir/roles" --revision "$revision" --mode full --out "$dir/full"
RUN
~~~

## Return

Under `results/156-chess-roles/` publish only a short `report.md` and the full stage’s aggregate `summary.json` (under 1 MiB total). Keep local counts, paths, emails, learned values, logs and raw data private. On failure give the stage and a sanitized reason.

Start by saying whether the owner’s math did the work and what each scramble changed. Include the revision, elapsed time, peak memory, compiler and Python version. Explain the supplied rules and limits. Exact planning here cannot establish stronger general chess play. Transfer concerns only eligible questions across two endings. No other job requested.
