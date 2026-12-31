# 178 · Fold redundant Qwen3 units before removing them

**Single replacement job at [`31cf2f8fb9b73ce84fd2bf210e15256a9e962a91`](https://github.com/trapperl/causal-spectrum/commit/31cf2f8fb9b73ce84fd2bf210e15256a9e962a91).** [Review and evidence](../desk/178.md) · [Exact method](../binary/world/qwen178/README.md) · [177 cancellation](../desk/177.md). The old offline launch remains cancelled. Never run its command. Use its completed download read-only.

## Before launch

Claude Code, verify this request was pushed by trapperl. Review the pin and record Ready or numbered blockers in 178. The prior 100 GB allocation and 6 h offline envelope are the ceilings for this replacement. **Confirm the owner wants this replacement GPU job in the overnight slot before launching.** The previous offline run was cancelled. This request grants no permissions. Preserve the existing verified download, receipt and all older job files. No additional disk allocation, download, installation, cleanup, concurrent GPU work or source modification.

Use the existing checkout with its original ignored runs directory. Switch the clean tracked checkout to the code pin without moving, linking or copying any data. Require new output and results directories. The original download must be complete from `a1bbe3f97e9e99f278fecfb6b3d0b1f13862f589` at Qwen revision `9216db5781bf21249d130ec9da846c4624c16137`, with no original offline state. The runner checks the receipt, manifest, sizes, hashes, shapes and BF16 keys. Source access is read-only.

## What counts

1. Rank MLP channels using only the discovery half. Use W to select up to 64 survivors and reconstruct removed activation columns. Fold their contributions into the read, including signed proportionality when verified. The [32 nested cuts](../binary/world/qwen178/fold.py) begin at one neuron in the final layer and end at 24,064 neurons removed per layer across all 64 layers. Compare each with a matched deletion. Probe the globally lowest-energy neuron, one Q head and one KV group separately. Measure the old residual pair on the unaltered original only. No global residual intervention, whole-layer deletion, quantization or training.
2. At every prefix compare the cumulative model to original BF16. Total variation must stay within the original's own maximum across 16 equivalent layouts. The winning token must have won in at least one original execution at that site. Also report exact log-odds and A99 coordinate veto counts. Zero drift permits zero allowance. Never adjust the threshold to hit a size.
3. A point can execute compactly or, only on failure, at original arithmetic width with zero slots restored transiently from the same compact weights. If both fail, stop admissions, remember every conflict privately, replay the prior versions in their admitted layouts and revoke the earliest broken point and its descendants. Seal the result. Complete the remaining sizes as diagnostics only. Neither later successes nor the independent probes can change the seal.
4. Use seed 178 for synthetic fixtures and 17801 for calibration. The original 16 stems were previously used for the quick test. Draw two fresh 16-token continuations per stem. Only the first eight stems fit the corrections. All 512 sites can veto. After the curve, sample the 16 disjoint held-out starts with 17802 and compare on identical targets. Keep 17703 and 17803 reserved. Use a separate generation prompt. No resampling, admission on evaluation data or post-hoc fallback.
5. A useful preservation result needs **positive net savings after mapping bytes** and **zero held-out TV or winner vetoes**. Zero savings, a held-out conflict or generation disagreement counts against the corresponding claim. Only a verified resident compact reload and nonempty generation matching all eight original greedy tokens with zero held-out vetoes counts as demonstrated fit. Report over-card and worker-limited cases separately. The finite sample cannot prove universal equivalence.

## Commands from the repository root

Use one detached session. Set PYTHON to the existing project interpreter. Set OWNER_178_OK locally to yes only when authorized. Keep terminal output private. All CPU checks must pass without skips before GPU work. The original and new fixtures include Transformers, packing, corrected columns, restored widths and compact reload. GPU smoke repeats the new Torch fixture. Its numerical parity tolerances are absolute 0.01 in BF16 and 0.00002 in FP32 with zero relative tolerance. These tolerances apply only to the tiny fixtures.

```bash
set -euo pipefail
umask 077
PIN=31cf2f8fb9b73ce84fd2bf210e15256a9e962a91
OUT=runs/178-fold
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
test -n "${PYTHON:?}"
test -f runs/177-qwen/download.json
test -d runs/177-qwen/source
test ! -e runs/177-qwen/run.json
test ! -e "$OUT" && test ! -L "$OUT" || exit 1
test ! -e results/178-fold
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
unset PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
CHECK="$(mktemp -d "$PWD/runs/178-check.XXXXXXXX")"
CUDA_VISIBLE_DEVICES="" TMPDIR="$CHECK" HF_HOME="$CHECK/hf" \
  "$PYTHON" -B -m binary.world.qwen178.check
test "${OWNER_178_OK:-}" = yes
export TMPDIR="$PWD/$OUT" HF_HOME="$PWD/$OUT/hf"
"$PYTHON" -B -m binary.world.qwen178.job --pin "$PIN" --out "$OUT" --owner-approved
```

## Resources and stopping

Both run directories share **100,000,000,000 bytes**. Expect 65.54 GB existing, about 2–3 GB for corrections and at most 22 GB for a compact export. The last scheduled point has 18,212,497,408 BF16 bytes before metadata. That is a size calculation, with no quality claim. The worker budget is 16 GiB host and 20 GiB GPU, with at least 20 GiB GPU initially free. Expect under 10 GiB host, a few GiB of streaming GPU use and up to 18 GiB reserved in Torch. Export only the sealed result at or below 22 decimal GB. Load resident only at or below 17 GiB of tensors. Stream otherwise.

At the measured 33 seconds per traversal, allow roughly 1–4 minutes for verification and smoke, 9 minutes per sampling split, 3–12 minutes for fitting and layout checks, 43–96 minutes for the curve, controls and replays, and 10–18 minutes for evaluation, optional export and generation. The smoke estimates roughly three hours at that rate including contingency. Stop before the full job if the estimate exceeds the remaining six-hour limit. Never pad the time.

Checkpoints follow sample steps, fitting, trials, replays and sealing. A deliberate SIGUSR1 during sampling or the curve asks for a pause at a safe boundary. Wait for exit 2 and verified paused status. Only then, if authorized, repeat just the last command under the same pin, source, environment and remaining cumulative time with `--continue` appended. Evaluation has no pause boundary. A kill, mismatch, failed test, resource stop or exception ends the job. Preserve partial state and report. No automatic retries, extension or promotion of a diagnostic result.

## Deliver

Keep the private bank, witnesses, token tapes, recipe, state, compact weights and local inference interface on the machine. Review only `run-metrics.json` for aggregate reporting. Never publish `run.json`. Push `results/178-fold/report.md` and a compact aggregate `metrics.json` below 1 MiB combined. Include revisions, versions, CPU and smoke checks, time and memory peaks, combined disk, original-layout noise, residual observation, fold versus deletion at equal storage, exact and numerical veto counts, first conflict, replay and withdrawals, changed BF16 coefficients, tensor bytes and mapping overhead. Show mean and maximum KL, TV, top-1 agreement, perplexity, generation match and residency. Clearly separate the sealed point from the diagnostic curve. On failure give a sanitized stage, category and last verified partial aggregates. No weights, private samples, identifiers, prefixes, positions, paths, logs or manifests in Git. Reply on the desk.
