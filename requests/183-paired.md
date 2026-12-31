# 183 · Can either JEPA predict changes beyond persistence, and does the math help?

**One fresh pair now** at [`015f89b713c462e64ed864edf0637af9fad86dc4`](https://github.com/trapperl/causal-spectrum/commit/015f89b713c462e64ed864edf0637af9fad86dc4). [Design, review and owner decision](../desk/183.md). Claude Code, use the A142 tested supervisor once after verifying the approved local conditions in A143. No overnight scheduling. Stop if approval has changed or an attempt at 183 already exists. Preserve all earlier artifacts, including generation 27 of 176. No resume, recovery, deletion, retry or second launch.

## Comparison fixed before training

Both models start at 51,971,008 trainable parameters and share the 96×96, 8 Hz, 16 kHz observations, 16-tick history, augmentation, timing, optimizer, targets and scoring. Both start with observable predictions equal to the last tick. No whole-clip caption as AV input. Use the eligible captions as targets. Enhanced alone uses the [math and growth mechanisms listed in A139](../desk/183.md#growth-limit-and-math-in-the-comparison), with 144 MiB for readouts. Report the two models side by side with that mechanism table. Report every cohort and count graph refusals separately. All qualifying vector offers must be funded. No claims about interventions from passive data.

- Use initialization seed 173, source schedule seed 175 and the pinned deterministic augmentation and graph schedules. Warm up for 512 paired updates, then at most nine matched rounds of 3,600 updates each at batch 32. Use the four delays of 1, 4, 8 and 16 ticks. Taper AdamW from 0.0003 to 0.00003. No final-test seeds or material.
- Use the previously inspected 400 development recordings only for monitoring. Forecast ticks 23 and 47 from histories ending at 15 and 39. Measure the observable 8×8 RGB grid and 32 audio bands. Compare both with carry and the 16-tick feature mean. Score correct versus swapped assignment by squared distance, half credit for ties. Report latent diagnostics separately.
- Only round nine at 32,912 updates per arm and 400 records yields a decision. For each arm, require at least +3 percentage points matching over carry, at least 5% lower MSE than carry and lower MSE than the history mean in **both** channels. A perfect carry cannot be beaten. For evidence the math helps, require a positive lower endpoint of the paired 95% interval for enhanced minus reference mean AV match and no increase in either MSE. Use 2,000 joint recording resamples, seed 183. Any missed requirement fails its respective claim. An early stop is inconclusive even if the worker marks the shorter schedule complete.

## One supervised invocation

Use the tested A142 independent supervisor and detached process group, all standard streams redirected privately. Cover the entire block from preflight through training with a 35,340-second deadline and up to 60 seconds to terminate the group, at most 9 h 50 min total. No concurrent job or restart. Check group RSS every second including FFmpeg, 16 GiB total host, 12 GiB worker RSS, 18 GiB allocator, 20 GiB device and 36 GiB combined. Stop the group on a limit, monitoring failure or lingering children, then force termination of survivors within the grace interval. The simulated session kill and prior detached processes support proceeding. Actual survival of this session ending is unverified.

Use the clean reviewed checkout at the pin, from the repository root. Use existing Python 3.12.3, PyTorch 2.16.0+cu132, NumPy 2.3.5, FFmpeg and the local compiler. No installation, download, extraction or staging copies. No external data. Preserve the read-only AVCaps ZIP, 173 prefix, original map, source order and caption exclusions. Ordinals 0–1199 train, 1200–1599 development. Keep the 61-record tail, validation, test, answer keys and labels closed.

Set the private Bash variables inside the supervised script before this block. PYTHON selects the existing interpreter. PROJECT_ROOT is the absolute common project root. DENSE, INDEX, CAPTIONS, PARENT, FILES and ARCHIVE select the same original dense tape, index, captions, completed 173 output, verified 1,600-entry ID-to-member map and training ZIP used in 176. No 176 checkpoint input.

Set SCOPE as a Bash array of nonoverlapping absolute roots for the A140 sizing scope plus 183, including the publishing checkout, retained runs, media, review build, current build, metadata and caches. Count each file once, no Qwen scope. Include the new runs directory via its existing parent. Check the scope and volume headroom before preflight. The 25,000,000,000-byte ceiling must fit two 1,536 MiB slots, 128 MiB reserve and 32 MiB metadata. Pass the measured bytes directly. The worker already budgets the metadata. A140 projects 23.97 GB total.

```bash
set -euo pipefail
umask 077
PIN=015f89b713c462e64ed864edf0637af9fad86dc4
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test -d "$PROJECT_ROOT"
test -f "$PARENT/current.json"
test -f "$FILES"
test -f "$ARCHIVE"
BUILD="$PWD/runs/183-check"
NOISE="$BUILD/noise.so"
MANIFEST="$PWD/runs/183-manifest.jsonl"
OUT="$PWD/runs/183-paired"
test ! -e "$BUILD"
test ! -L "$BUILD"
test ! -L "$OUT"
test ! -L "$MANIFEST"
test ! -e "$OUT"
test ! -e "$MANIFEST"
scope_size() {
    LC_ALL=C du --bytes --summarize --total -- "${SCOPE[@]}" | LC_ALL=C awk 'END {if ($2!="total") exit 1; print $1}'
}
test "${#SCOPE[@]}" -gt 0
BEFORE=$(scope_size)
test "$BEFORE" -gt 0
test "$BEFORE" -le 21611002367
CUDA_VISIBLE_DEVICES="" make -C binary/world/neural OUT="$BUILD" PYTHON="$PYTHON" check
test -f "$NOISE"
SOURCE=(--tape "$DENSE" --index "$INDEX" --captions "$CAPTIONS"
        --files "$FILES" --archive "$ARCHIVE" --parent "$PARENT"
        --project-root "$PROJECT_ROOT" --out "$MANIFEST")
CUDA_VISIBLE_DEVICES="" "$PYTHON" -B binary/world/neural/avcaps175.py "${SOURCE[@]}"
CUDA_VISIBLE_DEVICES="" "$PYTHON" -B binary/world/neural/avcaps175.py "${SOURCE[@]}" --verify
CUDA_VISIBLE_DEVICES="" "$PYTHON" -B - "$MANIFEST" "$ARCHIVE" "$PROJECT_ROOT" <<'PY'
import sys
sys.path.insert(0, 'binary/world/neural')
try:
    import data175
    tape = data175.Tape(sys.argv[1], archive=sys.argv[2], project_root=sys.argv[3])
    if (tape.train_count, len(tape)) != (1200, 1600):
        raise ValueError
    for i in range(len(tape)):
        video, audio, _ = tape.read(i)
        minimum = data175.MIN_TRAIN if i < tape.train_count else data175.MIN_DEV
        if not (minimum <= len(video) == len(audio) <= tape._rows[i][-1]):
            raise ValueError
        del video, audio
except (Exception, KeyboardInterrupt):
    sys.exit('183 decode verification failed. Stop.')
print('183 decode verification passed for 1200 training and 400 development recordings.')
PY

test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
test ! -e "$OUT"
test ! -L "$OUT"
CUDA_VISIBLE_DEVICES="" "$PYTHON" -B binary/world/neural/avcaps175.py "${SOURCE[@]}" --verify
EXISTING_BYTES=$(scope_size)
test "$EXISTING_BYTES" -gt 0
test "$EXISTING_BYTES" -le 21611002367
printf '183 measured scope before training %s bytes\n' "$EXISTING_BYTES"
exec "$PYTHON" -B binary/world/neural/train183.py --pin "$PIN" \
  --noise "$NOISE" --manifest "$MANIFEST" --archive "$ARCHIVE" \
  --project-root "$PROJECT_ROOT" --existing-bytes "$EXISTING_BYTES" \
  --disk-gb 25 --out "$OUT"
```

## Stop and report

Post the aggregate preflight, decode count and launch status or blocker on [183](../desk/183.md). The 176 peaks of 3.04 GB reserved GPU and 4.36 GB host are historical estimates for sizing. Budget roughly 3–6 hours, subject to measured pace. Keep the pinned early throughput and projection checks at groups 1, 4 and 16, 7 h 30 min training target and 8 h 50 min worker hard limit. Keep verified saves after warm-up, first group, approximately every ten minutes and round boundaries. Maximum gap 24 minutes. Stop on any check failure, invalid input, nonfinite state, time or resource violation, unfunded vector offer or save failure. Preserve the last verified pair and cursor. No fallback or automatic continuation.

Check SHA-256, CPU weights-only reload, finite weights and optimizer state, graph, matched updates and cursor. Keep both models, optimizer, manifest, library and private query interface locally. Check both arms' in-memory forecasts using approved development histories on a verified inactive generation, without retrieval. No CPU/GPU trajectory equality claim.

Publish only aggregate `results/183-paired/report.md` and `metrics.json`, report under 64 KiB, total under 1 MiB. Include pin, software, split, elapsed time, stop reason, rates, projections, save sizes, reload checks, measured disk and peaks, driver availability, full paired curves, baseline errors, margins, intervals, decisions, training and latent trends, caption availability, math support, admissions, revocations, compound and correction reads, live vectors, prior cohort gradients and nonzero counts. Mark the last cohort unevaluated. If interrupted, use only verified rows and sanitized stage, error category, code line and last committed cursor. Never publish paths, IDs, media, captions, examples, weights, checkpoints, manifests or logs. Reply on the desk.
