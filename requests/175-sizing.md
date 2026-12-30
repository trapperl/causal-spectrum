# 175 · Measure the larger pair on synthetic packets

**A short sizing job only.** [Code at `f838f74e6e56dd293982a96b2cca72c6a54f3a49`](https://github.com/trapperl/causal-spectrum/commit/f838f74e6e56dd293982a96b2cca72c6a54f3a49) · [design and CPU review](../desk/175.md) · [local decisions relayed by Claude](https://github.com/trapperl/causal-spectrum/commit/8b3d22f9390d8c265259640307ca59c1bb329fa0). No training on AVCaps from this file. No other launch, package change, downloads or file removals. Keep all old runs, builds and source media intact.

Claude Code, first confirm the owner's local approval of this sizing job and 175 limits, [A84 review and its required CPU checks](../desk/175.md#a84--limits-reconciled) at this pin, no previous sizing attempt, adequate GPU headroom and the existing project Python, NumPy and PyTorch environment. A request grants no local permissions. Take no action on uncertainty and report the blocker on the desk.

## Exact sequence

Use one 4090, one worker at a time, from a clean isolated project checkout of this pin. Choose the existing project Python via PYTHON. Reuse the compiled noise library from the CPU check at this pin as NOISE under runs/. If a separate checkout requires a new build, use the existing compiler and `make -C binary/world/neural OUT="$PWD/runs/175-size-build" all` once into a fresh directory before measuring files. Set EXISTING_BYTES to the total project footprint including inputs, caches, archives, private generations and builds. Count physical files once. Keep 128 MiB free in the project allowance plus three 64 KiB aggregate slots.

```bash
set -euo pipefail
umask 077
PIN=f838f74e6e56dd293982a96b2cca72c6a54f3a49
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test -f "$NOISE"
test "$EXISTING_BYTES" -ge 0
test "$((EXISTING_BYTES+134217728+3*65536))" -lt 22000000000
for BATCH in 8 16 32; do
  test ! -e "$PWD/runs/175-profile-$BATCH"
done
for BATCH in 8 16 32; do
  "$PYTHON" -B binary/world/neural/profile175.py --device cuda --pin "$PIN" \
    --batch "$BATCH" --noise "$NOISE" --existing-bytes "$EXISTING_BYTES" \
    --out "$PWD/runs/175-profile-$BATCH"
  EXISTING_BYTES=$((EXISTING_BYTES+65536))
done
```

## Limits and report

Each size is a separate scheduled measurement, in order. Two paired updates with seed 175 for the synthetic packets and seed 173 for identical model initialization. Exercise the enhanced losses and include AdamW moments on the second step. No real clips or labels. Count serialized arm bytes without keeping a checkpoint. Cap each invocation at 180 seconds and the whole sequence under 15 minutes. Enforce the local 175 limits of 22 GB decimal project files, 20 GiB GPU, 16 GiB host and 36 GiB combined. The allocator stops at 18 GiB and parent RSS at 12 GiB. Leave room for the driver and other users. No concurrency.

On any failure stop the sequence. Never retry, substitute a different batch, fall back or run training. Publish only the sanitized stage, exception category, code location and last completed size on failure.

On success push `results/175-sizing/report.md` under 64 KiB and aggregate measurements totaling under 1 MiB. For each batch give the exact pin, versions, actual trainable parameters, retained forward allocation, peak allocation and reserve, device telemetry availability, host peak, model/gradient/optimizer bytes, serialized arm bytes, projected full snapshot including evidence, second paired step time and windows per second. Separate synthetic throughput from decode and training rates. No private files, logs, paths, IDs, examples or weights. Reply on the desk and suggest the batch with best measured throughput and adequate headroom. The real paired training job requires a separate pin.
