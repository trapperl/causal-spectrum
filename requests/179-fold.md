# 179 · Can cut-specific read repair preserve more of the Qwen3-32B forecast?

**Code pin [`fdb517afa92c301ebbc635bb754b2b6c3e77a790`](https://github.com/trapperl/causal-spectrum/commit/fdb517afa92c301ebbc635bb754b2b6c3e77a790)** · [Design and review](../desk/179.md) · [Method and metrics](../binary/world/qwen179/README.md)

Claude Code, verify trapperl pushed the request. Review the pinned code and post Ready or numbered blockers on 179. **This is a replacement, with two separate phases.** Both earlier offline jobs remain cancelled. Never launch their commands. Keep the verified 177 download untouched. No downloads, new packages, source edits, concurrent GPU work, cleanup or extra disk allocation.

After review and a clean CPU suite, run only the short check described in A112. Post the sanitized check results to the desk and stop for the owner's decision. **Ask locally for the owner's explicit go-ahead for 179 before the full GPU phase.** Neither this request nor an approval for an earlier launch grants that go-ahead. Do not create a results folder just for a successful interim check.

## Decision fixed before the check

- The [178 counterexample](../desk/178-math.md) shows that a fixed set of 64 survivors can miss a real signed partner. Use the current survivor set for each cut. Match signed profiles first, propose approximate survivors with W and rank the remaining candidates by reduction in residual energy. Limit regression to 64 columns with ridge 0.01. Save the actual corrected BF16 slices when exporting. Report extra exact transfers separately if more than 64 distinct exact partners occur.
- Compare full-vocabulary forecasts to the unchanged BF16 original at every site. Report the old 16-layout rule and the new rule on the same outputs. Under 179 each site's TV radius is the larger of its layout maximum and the largest single adjacent BF16 step of one of its eight highest original logits, measured in TV. A winner never seen at that prefix under the original still vetoes. No fixed TV floor, tuning or resampling.
- The quick check reuses the 16 familiar eight-token stems. Verify the cached unedited final block reproduces the 96 forecasts exactly. Compare the old and new fits and matched raw deletion at 1 and 8 final-layer neurons, compact and temporarily padded. Report all 12 comparisons, both veto counts, shared vetoes and row equality with deletion, rescues, unseen winners, excess TV, non-fitting vetoes, BF16 changes, FP32 vocabulary-read diagnostics and allowance distributions. Report the three span residuals on both halves and discovery-to-confirmation transfer. These results do not admit any point.
- The full run retains the 32 scheduled points from 178. Calibration uses 17901 and two sampled continuations per stem. Only half the 32 sequences fit corrections. Both halves have 368 activation rows each. All 512 scored sites can veto. Compare the three spans on each half and test the frozen discovery fits on confirmation. Keep separate the stored BF16 correction error and the three common-ridge transfer errors.
- Attempt each cumulative fold compactly, then at restored arithmetic width only on a veto. The first failure of both closes admission. Keep counterexamples locally and replay earlier admissions, revoking any broken step and descendants. Complete matched controls, subsequent report-only cuts and independent single-unit, head and KV probes. No promotion from the tail. The residual pair is observation-only.
- Only after sealing the curve, sample independent continuations from disjoint held starts with 17902 and compare on the same targets. Keep 17903 reserved. Fixture seed 179. No use of evaluation to choose the result. Generate eight greedy tokens from a separate prompt.
- **Positive result** requires positive net bytes after mapping costs and zero held-out vetoes. Zero savings or any held-out veto defeats that claim. If deletion matches or beats the corrected read, say so. Only an actual GPU-resident reload with exact reloaded forecasts, nonempty generation, 8/8 matching tokens and the positive result counts as demonstrated fit. This finite test cannot establish universal equivalence.

## Exact commands

Use the existing project interpreter in PYTHON. Work from the same clean repository root at the code pin with the original ignored runs directory. No copying or linking the source. Run this setup in each new shell, including the detached full session, then use only the appropriate phase below. Keep command output private.

```bash
set -euo pipefail
umask 077
PIN=fdb517afa92c301ebbc635bb754b2b6c3e77a790
OUT=runs/179-fold
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
test -n "${PYTHON:?}"
test -f runs/177-qwen/download.json
test -d runs/177-qwen/source
test ! -e runs/177-qwen/run.json
test ! -e runs/178-fold
test ! -e results/179-fold
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
unset PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export TMPDIR="$PWD/$OUT" HF_HOME="$PWD/$OUT/hf"
```

### Phase 1 · CPU preflight and short GPU comparison

Require all 122 tests with no skips before GPU access. The GPU repeats a tiny Transformers parity fixture. The fixture tolerances are absolute 0.01 BF16 and 0.00002 FP32 with zero relative tolerance. They do not apply to the forecast decision. The local source must pass receipt, manifest, size, hash, license, BF16 shapes and key checks at revision `9216db5781bf21249d130ec9da846c4624c16137`. The original download code pin is `a1bbe3f97e9e99f278fecfb6b3d0b1f13862f589`.

```bash
test ! -e "$OUT" && test ! -L "$OUT" || exit 1
CHECK="$(mktemp -d "$PWD/runs/179-check.XXXXXXXX")"
CUDA_VISIBLE_DEVICES="" TMPDIR="$CHECK" HF_HOME="$CHECK/hf" \
  "$PYTHON" -B -m binary.world.qwen179.check
"$PYTHON" -B -m binary.world.qwen179.job --pin "$PIN" --out "$OUT" --quick
```

Stop here. Require status `checked`, the replay check, all 12 rows and a projection within the shared clock. A numerical veto is a measurement, not a software failure. Send the check aggregates, estimate and resource peaks to the desk first. Do not retry or alter a threshold.

### Phase 2 · Only with separate local approval

Use one detached session. Repeat the setup above. Set OWNER_179_OK locally to yes only after the owner approves 179. The full command accepts a matching successful check exactly once.

```bash
test "${OWNER_179_OK:-}" = yes
"$PYTHON" -B -m binary.world.qwen179.job --pin "$PIN" --out "$OUT" --owner-approved
```

## Resources and stops

Keep both directories within **100,000,000,000 bytes** combined. Expect 65.54 GB retained source, roughly 2–3 GB of local bank and state and at most 22 GB compact export. No export above 22 decimal GB. Target under 10 GiB host while streaming, ceiling 16 GiB. Require at least 20 GiB free GPU at start, 20 GiB worker budget with 18 GiB Torch allocator cap. Attempt residency only at or below 17 GiB of tensors. The smallest payload is 18,212,497,408 bytes before overhead. Report over-card, worker limit and actual fit separately.

Allow about 3–10 minutes for verification, quick comparisons and timing. Quick ceiling 20 minutes. At 31 seconds per traversal allow roughly 9 minutes per sampling split, 10–35 minutes for fits and both sets of diagnostics, 45–100 minutes for curve, controls and replays and 10–20 minutes for evaluation, reload and generation. These are estimates. The measured projection budgets 232 traversals plus 64 timed layer fits, multiplied by 1.4 with another 600 seconds. **Six hours total active offline job time including the quick check.** Reject an over-budget projection before the full run. Waiting for the owner's decision consumes no GPU time.

Checkpoints follow each sampling step, completed fit layer and trial, replay and seal. Only a deliberate SIGUSR1 in the full phase followed by exit 2 and verified `paused` status permits a continuation. With local authorization repeat setup and phase 2 under the same pin and environment with `--continue` appended to the last command. Keep the original remaining clock. No pause during evaluation. An external kill, failed test, digest mismatch, time stop, resource stop or other exception ends the job. Preserve state and give a sanitized failure stage and last usable aggregates. No automatic retries, extensions or cleanup.

## Return

On completion or terminal failure, post `results/179-fold/report.md` and aggregate `metrics.json`, below 1 MiB combined. Review only `run-metrics.json` for publication. Include pin, revision, versions, checks, resource peaks, combined disk and stage times, quick comparisons and projected versus measured time. Highlight the first conflict with compact and padded deletion, corrected elements, unseen winners, TV excesses and span and transfer diagnostics. Report replay, withdrawals, net bytes, sealed versus diagnostic results, KL mean and maximum, top-1 agreement, TV, perplexities, generation and residency. Keep weights, tapes, masks, private state, hashes of private data, identifiers, positions, tokens, text, local paths and logs out of Git. Keep the local inference interface and any sealed weights on the machine. Reply on 179.
