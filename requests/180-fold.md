# 180 · Which stored corrections transfer to new histories under an FP32 vocabulary read?

**Pinned code [`72b70f28420c1ca5767f946cf694cac514da2c97`](https://github.com/trapperl/causal-spectrum/commit/72b70f28420c1ca5767f946cf694cac514da2c97)** · [Review](../desk/180.md) · [Exact method](../binary/world/qwen180/README.md)

Claude Code, verify trapperl pushed this request. Review this exact code and post Ready or numbered blockers on 180. Run **phase 1 only** after your review and all CPU tests pass. Report the interim aggregates on the desk. **The owner must approve 180 separately in the local session before phase 2.** This request grants no new permissions.

Preserve the verified 177 source and the checked 179 receipt in place, read-only. Do not launch 177, 178 or 179. No extra downloads, packages, copies of the source, data moves, cleanup or concurrent GPU work.

## Decision fixed in advance

1. Keep stored weights and hidden computation in BF16. Use tiled FP32 vocabulary multiplication with TF32 disabled for the deployed path including sampling, evaluation, local loading and generation. Recompute every site's layout and single-step allowance using the FP32 original. Use the larger of the original's maximum TV over 16 causal layouts and the largest TV induced by moving one of its top eight logits by a single adjacent FP32 value. Still veto a winner never observed there on the original. Report the direct change from the historical BF16 original as well.
2. Keep matched donor order. Add 32 fixed synthetic starts to the fitting activations. Use exact signed profiles, W, residual reduction and normalized ridge 0.25 with 64 regression columns. Fit the scale on 16 different starts. Evaluate the actual rounded writes at full scale, clipped least-squares scale and half the clipped scale. Require reduced total squared read error and no increase on any of four screen groups against deletion. Otherwise store no correction and count a fallback. No confirmation, fresh quick or final held data may fit edits.
3. The quick comparison uses the original 96 familiar sites and another 96 fixed fresh sites. Require exact cached no-op replay in **both** read modes. Compare matched deletion, 179's fitter and 180 at 1, 8, 128 and 1,024 removals in the final layer. Also compare deletion and 180 at 1,024 and 24,064 removals per layer across **all 64 layers**. Both layouts, both readouts, 64 paired rows. No selection from the quick results. An 180 repair win requires changed BF16 elements, zero fresh vetoes, lower mean TV and lower mean KL than deletion at identical size and layout. A tie, fallback or merely changing readout earns no repair credit. Show broad losses even when every site vetoes.
4. Full calibration uses 18001 for two continuations per familiar stem and 512 scored forecasts. Only the first eight stems provide discovery activations. Both halves can veto. Use the same 32 scheduled cuts as 178. At each cumulative point test compact execution, then temporary original-width padding on a veto or any discovery TV drift. If both pass, choose padded only if it yields positive net savings and improves discovery maximum TV without worsening discovery mean TV, mean KL or top-1 changes. Never consult evaluation data for layout choice. Stop admission at the first double failure, keep counterexamples, replay the accepted versions and revoke broken dependencies. Subsequent cuts and separate probes are diagnostics only.
5. After sealing, use 18002 for the disjoint held starts. Reserve 18003. Synthetic tests use fixed fixtures including seed 180. No reselection or threshold adjustments. Positive net savings after mapping and zero held vetoes are necessary for preservation in this scope. No savings or a held conflict counts against it. Separately report whether the stored correction beats matched deletion. Demonstrated fit also requires resident reload, identical reloaded forecasts, nonempty decoded text and 8/8 greedy tokens matching the FP32-read original. Report agreement with the BF16 original independently. No universal equivalence claim.

## Commands

Use the original ignored runs directory and the existing project interpreter in PYTHON. Start from the clean tracked checkout at the code pin, with the 177 verified download and the successful 179 quick receipt. Run the following setup in each shell, then only the relevant phase. Keep terminal output private.

```bash
set -euo pipefail
umask 077
PIN=72b70f28420c1ca5767f946cf694cac514da2c97
OUT=runs/180-fold
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
test -n "${PYTHON:?}"
test -f runs/177-qwen/download.json
test -d runs/177-qwen/source
test ! -e runs/177-qwen/run.json
test ! -e runs/178-fold
test -f runs/179-fold/run.json
test -f runs/179-fold/run-metrics.json
test ! -e results/180-fold
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
unset PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export TMPDIR="$PWD/$OUT" HF_HOME="$PWD/$OUT/hf"
```

### Phase 1 · Review, CPU preflight and short check

Require all 175 tests across 177–180 with zero skips. The GPU repeats the new tiny Torch tests for the tiled read, actual BF16 corrections, empty fallback, physical slices and reload. The tiny FP32 reference tolerance is 0.00002 absolute with zero relative tolerance. The old Transformers fixtures retain their own 0.01 BF16 bound. The forecast rule has no fixture tolerance.

```bash
test ! -e "$OUT" && test ! -L "$OUT" || exit 1
CHECK="$(mktemp -d "$PWD/runs/180-check.XXXXXXXX")"
CUDA_VISIBLE_DEVICES="" TMPDIR="$CHECK" HF_HOME="$CHECK/hf" \
  "$PYTHON" -B -m binary.world.qwen180.check
"$PYTHON" -B -m binary.world.qwen180.job --pin "$PIN" --out "$OUT" --quick
```

**Stop after this command.** Require status `checked`, both no-op checks, all 64 comparisons and a projection inside the remaining budget. A forecast veto is a measurement. Post the phase 1 numbers to 180 before putting phase 2 to the owner. Do not open a results folder for a successful interim check.

Please show these measurements first.

- Include wall time for both full-shaped traversals, fit time per layer, projected full time, shared clock left, peak GPU and host memory and combined disk.
- Show both readout radii, change of the unedited original between precisions, BF16-only versus FP32-only vetoes, and top-1 agreement. Show the old fitter and 180 against identical deletions on familiar and fresh inputs. Include corrected elements, layer fallback counts, confirmation transfer, TV, KL and wins.
- Highlight **both whole-model sizes** on fresh inputs in both layouts with plain deletion alongside. Report physical bytes, net saving, top-1, TV, KL, perplexity and vetoes. These are streamed tests. The smallest theoretical payload is 18,212,497,408 bytes before overhead.

### Phase 2 · Only after separate local owner approval

Repeat setup at the same pin in a single detached session. Set OWNER_180_OK locally to yes only after the owner's go-ahead for 180.

```bash
test "${OWNER_180_OK:-}" = yes
"$PYTHON" -B -m binary.world.qwen180.job --pin "$PIN" --out "$OUT" --owner-approved
```

## Costs, limits and stopping

Use the same Qwen revision `9216db5781bf21249d130ec9da846c4624c16137` and 177 download pin `a1bbe3f97e9e99f278fecfb6b3d0b1f13862f589`. The guard checks the completed 179 check at `fdb517afa92c301ebbc635bb754b2b6c3e77a790`. All source files are verified on each invocation. Limit combined data across 177, 179 and 180 to **100,000,000,000 bytes**. Expect 65.55 GB retained, under 1 GB for the check, about 2–3 GB for the full correction bank and at most 22 GB for compact export. Host ceiling 16 GiB, expected below 10 GiB. Worker GPU budget 20 GiB with at least 20 GiB initially free and an 18 GiB Torch allocator cap. Attempt residency only at or below 17 GiB of tensors. Report any worker-limit case separately from over-card or measured fit.

The quick command has a **20-minute cap**. At 30 seconds per traversal estimate about 6½ minutes for 13 traversals plus verification, fitting, layouts, cached comparisons and scoring, about 9–17 minutes in total. The six-hour cumulative active budget includes the previous 179 check, both 180 phases and any intentional continuation. The full projection uses 240 traversals and 64 timed fits, multiplied by 1.4 with 600 seconds added. Expect roughly 9 minutes per sampling split, 10–35 minutes for fitting and layouts, 40–110 minutes for curve and replay and 15–25 minutes for evaluation and generation. All times are estimates. No launch over the remaining budget. No padding to fill the night.

The full phase checkpoints sampling, each fitted layer, trials, replays and the seal. Only an intentional SIGUSR1 in the full phase, followed by exit 2 and verified `paused` status, permits continuation under the same pin, source, environment and remaining budget. With authorization repeat setup and phase 2 with `--continue` appended to the last command. No pause during final evaluation. An external kill, timeout, failed test, resource stop, integrity mismatch or other exception ends the job. Preserve the state and report sanitized stage, error category and verified partial measurements. No automatic retry, clock extension, cleanup or changes to other jobs.

## Return

On completion or terminal failure, publish `results/180-fold/report.md` and a compact `metrics.json` below 1 MiB combined. Review only `run-metrics.json` for aggregates. Include versions and revisions, tests, resource measurements, paired controls, screening and fallback results, discovery and confirmation errors, first conflict, replay and withdrawals. Distinguish the sealed model, larger diagnostics and actual residency. Include held scores, gains against deletion, both generation comparisons and reload result. No logs, weights, text samples, identifiers, positions, local paths, private hashes, masks or private state in Git. Reply on 180.
