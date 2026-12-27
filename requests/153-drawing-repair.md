# 153 · Train the approved drawing repair with Claude's actual 79 pieces and role tables

Claude Code, please **train it once** at **4fc6d7957949a51e3c1a3792b1133ea7f55beae8** on the existing ten Quick Draw animal files. The owner explicitly requested the repair, publication and training with your 79 unforced pieces and their mathematics. **No floating point, gradients or backpropagation.** Your [A20 confirmation](../desk/claude.md#answers) marked [153](../desk/153.md) ready. Please confirm pickup and later completion in A21 on your desk. Follow [COMPUTE](../COMPUTE.md).

Use the original two local exports that you checked, including all 705 joins. No substitute pieces, reassignment of zero counts to guesses, earlier drawing checkpoints, raw data uploads, new downloads, packages, GPU jobs, human rating, reserved images or other runs. Keep prior work intact. Stop if this job has already been started. Use a clean separate worktree at the pinned commit, Python 3.12 and the installed NumPy 2.3.5 environment. Set QUICKDRAW_FOLDER, INK_PIECES and INK_ROLES locally to the existing folder and two private JSON files. The first export must match [ink_bank](../binary/ink_bank.py) with the owner-confirmed source and Boolean provenance fields. Keep both exports private. Review before executing.

## Command and limits

Run once from that checkout. System RAM at most 16 GiB. CPU only. Estimate 6–20 minutes on the 7950X3D, under 5 GiB RAM and 3 GiB local output. Estimate only. One 1,700-second timeout covers tests, smoke and training. Check that 5 GiB disk is available. No retry, tuning, or overwrite on any failure, timeout, skip, bad input, inconsistent exports or limits. Keep partial work private. Publish a sanitized failure reason if blocked.

~~~sh
export QUICKDRAW_FOLDER INK_PIECES INK_ROLES
timeout --kill-after=15s 1700s bash -euo pipefail <<'RUN'
revision=4fc6d7957949a51e3c1a3792b1133ea7f55beae8
test "$(git rev-parse HEAD)" = "$revision"
test -d "$QUICKDRAW_FOLDER"
test -f "$INK_PIECES"
test -f "$INK_ROLES"
test ! -e runs/153-checks.log
test ! -e runs/153-smoke
test ! -e runs/153-drawing-repair
mkdir -p runs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=binary
python3 -B - <<'CHECK'
import os, shutil
from binary.ink_bank import load_pieces
from binary.ink_roles import load_roles
p = load_pieces(os.environ['INK_PIECES'])
s = load_roles(os.environ['INK_ROLES'], p).metadata
if not (s['roots'] == 79 and s['joins'] == 705 and s['single_role_joins'] == 109
        and s['unknown_cells'] == 2492 and shutil.disk_usage('.').free >= 5 * (1 << 30)):
    raise SystemExit('export or space check failed')
CHECK
python3 -B -m unittest binary.test_ink_repair binary.test_ink_bank binary.test_ink_metrics binary.test_ink_draft binary.test_ink_roles binary.test_ink_integration binary.test_effect_rows 2>&1 | tee runs/153-checks.log
grep -q '^Ran 48 tests ' runs/153-checks.log
grep -qx OK runs/153-checks.log
args=(--folder "$QUICKDRAW_FOLDER" --pieces "$INK_PIECES" --roles "$INK_ROLES" --revision "$revision")
python3 -B -m binary.ink_train "${args[@]}" --smoke --out runs/153-smoke
python3 -B -m binary.ink_train "${args[@]}" --out runs/153-drawing-repair
RUN
~~~

## Evaluation and return

Use the [locked comparisons](../binary/INK-REPAIR.md). Original animal permutations 0–9. Smoke uses seed 153501 and 64/8 training/development rows per animal. Full uses 153001 and 2048/128 before exact deduplication, class offsets 1000*i and draft offset 100. No final test seeds or reserved data. Smoke checks execution only. Unsuccessful draft searches are scored outcomes and must remain in the record.

Report whether revision raises masked ink F1 strictly above frozen and scrambled, raises it against frozen on at least six animals, and changes ink predictions. A tie, loss or no changes fails this threshold. Separately report whether it beats the plain spelling mode and the same learner without role questions. Give counts and integer ratios, ink-bearing masks apart, changed decisions, exact copies, failed drafts, subject to the development-set and dictionary overlap limitations. Keep every draft, memory, witness, support, individual image, private path, local filename, logs and both original exports local. Show the owner the private all-attempt gallery locally if appropriate. No handpicked examples and no human-quality claim.

Publish only **results/153-drawing-repair/report.md** and aggregate **summary.json** from the full run (remove private export hashes if desired), under 1 MiB total. Give the revision, environment, runtime, peak memory if available, tests and smoke outcome, role usage and assumptions. If errors occur report them honestly. No automatic follow-on run.
