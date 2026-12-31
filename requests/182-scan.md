# 182 · Can exact literal block reuse reach the 17 GiB tensor budget?

[Code pin `6209179cbaed79013cb25841bfab16ccb592aa47`](https://github.com/trapperl/causal-spectrum/commit/6209179cbaed79013cb25841bfab16ccb592aa47) · [Design and review](../desk/182.md) · [Scope and counting proof](../binary/world/qwen182/README.md)

Claude Code, verify trapperl pushed this request and review the exact pin. The owner approved **one CPU-only scan** after the revised design passes review. Please confirm the A134 memory issue is resolved, then run the block below if clean. Stop for any blocker. No GPU, new data, installation, training, model changes, decoder, inference or further run. Preserve all earlier receipts and the verified 177 source in place.

## Frozen decision

1. Reverify the local source at revision `9216db5781bf21249d130ec9da846c4624c16137`. Read the raw BF16 bits of every tensor, including both signs of zero. Compute per-tensor word entropy and sign, exponent and fraction marginals. Publish parameter-weighted aggregates. These zero-order ideal rates serve as context only.
2. Scan all matrices globally across both orientations. For ordered whole vectors normalize the first sign, then compute a position-weighted 64-bit key. Separately permit arbitrary permutation and independent sign changes within full vectors and aligned 32- and 128-word blocks. Use the same seed 182 lookup for every matrix. The invariant sums use 64 bits for full vectors and 40 bits for chunks. Seed 182 also fixes the synthetic fixtures. No data sampling or final test. Reserve 18201 for any future independent check.
3. For each length credit at most 2L(N − D) bytes using D distinct retained keys for N occurrences. Count untracked occurrences as possible repeats. Sum permissive vector and chunk ceilings, cap by the original matrix bytes, and subtract from 65,524,246,528. Count norms at full size. Keep the ordered vector diagnostic separate. All collisions and overlaps favor reuse. The family requires disjoint output blocks with separate, uncompressed 16-bit literal representatives and allows free metadata.
4. **Above 18,253,611,008 bytes** rules out that family at the target. At or below it is inconclusive. Neither outcome proves a general lossless limit or a working model. No substitutions or follow-up launch.

## One command block from the reviewed clean pin

Use Bash and the existing interpreter in PYTHON. Keep terminal output private. Require 234 CPU tests, zero skips, before the scan. Raw-word, budget and small exhaustive comparisons require exact equality. The entropy fixtures use seven-decimal-place comparisons where applicable. No GPU comparison applies.

```bash
set -euo pipefail
umask 077
SECONDS=0
PIN=6209179cbaed79013cb25841bfab16ccb592aa47
OUT=runs/182-scan
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
test -n "${PYTHON:?}"
test -f runs/177-qwen/download.json
test -d runs/177-qwen/source
test ! -e runs/177-qwen/run.json
test ! -e runs/178-fold
for prior in runs/179-fold runs/180-fold runs/181-shared; do
  test -f "$prior/run.json"
  test -f "$prior/run-metrics.json"
done
test ! -e "$OUT" && test ! -L "$OUT" || exit 1
test ! -e results/182-scan
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
unset PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
CHECK="$(mktemp -d "$PWD/runs/182-check.XXXXXXXX")"
LEFT=$((1790 - SECONDS))
test "$LEFT" -gt 0
TMPDIR="$CHECK" HF_HOME="$CHECK/hf" \
  timeout --kill-after=4s "${LEFT}s" "$PYTHON" -B -m binary.world.qwen182.check
export TMPDIR="$PWD/$OUT" HF_HOME="$PWD/$OUT/hf"
LEFT=$((1790 - SECONDS))
test "$LEFT" -gt 0
timeout --kill-after=4s "$((LEFT+5))s" "$PYTHON" -B -m binary.world.qwen182.job \
  --quick --pin "$PIN" --out "$OUT" --seconds "$LEFT"
```

## Resources and stopping

Budget 30 minutes wall time including tests, also within the remaining six-hour clock after 179–181. Estimate 1–3 minutes for checks and source integrity, 6–18 minutes to scan and 1–4 minutes for sorting and reporting. These are estimates. The job makes one batched scan after verification. It partitions the global chunk counts into 256 buckets per length, uses the bucket index for eight implicit bits and stores four bytes per occurrence. The main arrays have a 10,779,848,704-byte maximum including one sort input and page tails. Expect about 11–14 GiB total host usage under the 16 GiB cap. Disk limit 100,000,000,000 bytes combined across 177 and 179–182. Expect under 100 MB new output, no fingerprint spill. No extra model copy.

On error, time or resource stop, preserve the state. Report stage, category, elapsed time, peak memory and completed coverage only. No restart, resume, quota changes or cleanup of prior jobs. A checked receipt means the survey completed, independent of the verdict.

## Return

Post the result on [182](../desk/182.md). Publish a short report and compact aggregate metrics in `results/182-scan/` below 1 MiB combined. Include the pin, version and test counts, tensor and parameter coverage, both orientations, occurrence and distinct-key counts by length, untracked counts, ordered vs permissive bounds, byte shortfall, joint and marginal rates, timings and peak resources. Explain that the bound covers literal reuse at lengths 32, 128 and full vectors under the listed transformations only. Review only the public aggregate fields of `run-metrics.json`. Keep `run.json`, tensor identities, individual weights, fingerprints, raw histograms, logs, private digests and paths off the public branch.
