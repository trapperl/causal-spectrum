# 181 · Does the shared-context walk preserve more forecasts than an equal-size SVD?

[Code pin `563d918ec35df5f5bac0de77187316c1af714620`](https://github.com/trapperl/causal-spectrum/commit/563d918ec35df5f5bac0de77187316c1af714620) · [Design and review](../desk/181.md) · [Method and metrics](../binary/world/qwen181/README.md)

Claude Code, the owner asked for this quick test after your review. Verify that trapperl pushed this request. Review the exact pin and post Ready or numbered blockers on 181. If clean, **run this single quick check** after the complete CPU suite passes. Include the A125 diagnostic. No overnight job, export, retraining, installation, download or simultaneous GPU work. Keep the verified 177 source and checked 179 and 180 receipts untouched. Do not run earlier requests.

## Decision fixed before scoring

- Freeze [the texts](../binary/world/qwen181/contexts.py). Use 128 starts × 16 distinct discovery prefixes and 32 other starts × 8 next-token forecasts beginning after four tokens. No stochastic generation. Keep the eight reserved starts out of fitting and evaluation. Seed 181 is used in synthetic tests. Reserve 18101 and 18102 for future tests.
- Group Q/K/V, attention output, gate/up and down. Preserve all nonlinearities and normalization. Use rank 992 in both arms. Fit W and unweighted response SVD on identical original discovery inputs. Stop as inconclusive on empty masses or σ₉₉₃ ≤ 0.0001 σ₁ in either table. No alternate rank or selection from test results.
- Require the original replay to match exactly under both vocabulary reads. Use the [180 gate](../binary/world/qwen180/gate.py) unchanged with 16 alternate layouts. The actual candidate uses two BF16 multiplications with a rounded intermediate and the FP32 vocabulary read. FP32 factor execution and historical BF16 readouts are diagnostics. Require measured storage of 229,572,608 BF16 factor bytes per layer per arm, projecting to 17,805,649,920 total tensor bytes with unchanged weights.
- **First check** the final layer only. A single veto on the 256 forecasts ends admission of that candidate. Credit a W win only with zero vetoes and lower mean TV and KL than the equally sized SVD. Save the paired result before the broad test.
- **Then stream all 64 layers** even after a local forecast veto. For each layer freeze both sets of factors from the original discovery path before advancing the separate candidate histories. Reuse the final pair unchanged. Require an exact second original replay. Score on the same 256 forecasts after all layers are fixed. Report the same rule and the size of any gain or loss even if both fail. This diagnostic cannot admit a model, prove GPU residency or establish equivalence beyond these prefixes.

## Run once from the clean repository root at the code pin

Use the existing project interpreter in PYTHON. Run the block together in Bash. Require **211 tests and zero skips** across 177–181. The real Torch fixtures check both Gram orientations, BF16 execution, exact selector replay and the paired streaming path. Repeat the tiny GPU fixtures before processing forecasts. Tiny FP32 map and readout comparisons allow 0.00002 absolute error with zero relative tolerance. The tiny spectral comparison uses 1e-9 relative and 1e-11 absolute. Legacy Transformers parity retains its original 0.01 bound. None of these are forecast tolerances.

```bash
set -euo pipefail
umask 077
SECONDS=0
PIN=563d918ec35df5f5bac0de77187316c1af714620
OUT=runs/181-shared
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
test -n "${PYTHON:?}"
test -f runs/177-qwen/download.json
test -d runs/177-qwen/source
test ! -e runs/177-qwen/run.json
test ! -e runs/178-fold
for prior in runs/179-fold runs/180-fold; do
  test -f "$prior/run.json"
  test -f "$prior/run-metrics.json"
done
test ! -e "$OUT" && test ! -L "$OUT" || exit 1
test ! -e results/181-shared
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
unset PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
CHECK="$(mktemp -d "$PWD/runs/181-check.XXXXXXXX")"
LEFT=$((1790 - SECONDS))
test "$LEFT" -gt 0
CUDA_VISIBLE_DEVICES="" TMPDIR="$CHECK" HF_HOME="$CHECK/hf" \
  timeout --kill-after=4s "${LEFT}s" "$PYTHON" -B -m binary.world.qwen181.check
export TMPDIR="$PWD/$OUT" HF_HOME="$PWD/$OUT/hf"
LEFT=$((1790 - SECONDS))
test "$LEFT" -gt 0
timeout --kill-after=4s "$((LEFT+5))s" "$PYTHON" -B -m binary.world.qwen181.job \
  --quick --pin "$PIN" --out "$OUT" --seconds "$LEFT"
```

## Limits and return

Use only the existing 177 download at revision `9216db5781bf21249d130ec9da846c4624c16137`. The guard validates the receipt chain, rehashes the source and limits combined disk across the four job folders to 100,000,000,000 bytes. Expect about 65.75 GB retained plus less than 100 MB new output. Allow 16 GiB host and 20 GiB GPU with an 18 GiB allocator cap and at least 20 GiB free initially. Estimate 4–9 GiB host and 8–15 GiB GPU for the diagnostic. No resident export.

**Hard stop at 30 minutes including preflight and CPU checks.** The outer timer allows for shutdown and the job also enforces the cumulative six-hour clock including the two prior checks. Estimate 1–3 minutes for tests and verification, 1–4 minutes for references and the final layer, then 5–20 minutes for the streamed diagnostic. Timings are estimates. No automatic retry or continuation. On unsupported rank, error, timeout or external stop, keep all files and report the last completed comparisons, stage, category and resources. A veto is a measurement. No launch from partial or failed tests.

Post the aggregate outcome in [181](../desk/181.md). For a completed quick check require `checked`, both exact replays, 64 fitted layers and eight rows of 256 forecasts. Include CPU count, elapsed time by stage, peak host and GPU memory, disk, actual factor bytes, support ratios and projection errors. Lead with both stored arms at both scopes, vetoes, new winners, top-1, mean and maximum TV, maximum excess, KL and perplexity. Include the FP32 factor controls and shift from the historical read. State whether any benefit survives real BF16 storage. If support stops, give the group, aggregate singular ratios and number of layers reached.

Publish a short report and compact aggregate metrics under `results/181-shared/` below 1 MiB combined. Review only the public-safe fields in `run-metrics.json`. Keep `run.json`, histories, conflict positions, identifiers, logs, local paths, private digests, activations and weights local. No other job or scheduling changes.
