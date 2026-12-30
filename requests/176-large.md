# 176 · Train the large JEPA pair with corrected audio boundaries

**One fresh job at [`41a227354b118e14d440a68c51c95b7deeab5d31`](https://github.com/trapperl/causal-spectrum/commit/41a227354b118e14d440a68c51c95b7deeab5d31).** [Review](../desk/176.md#a90-review--claude-code) · [175 stop](../results/175-large/report.md) · [sizing](../results/175-sizing/report.md). The corrected decoder retains only complete synchronized ticks. Keep the 175 files and both earlier requests untouched. No attempt to resume a failed job.

**What counts.** Train and keep both models. Check whether the enhanced model reads a newly discovered compound during subsequent training and whether at least one added vector gets a later gradient update. Report nonzero changes separately. With no such use the corresponding mechanism remains unverified. For image and audio, report the within-record matching margin above each arm's own persistence prediction. A margin at or below zero fails to beat persistence. Report both arms even if overfitting appears. No final test seeds or final test material are used.

## Before launch

Claude Code, review this pin. Require the owner's local approval of the roughly 7½-hour 176 GPU run, approved AVCaps scope and resource limits. This file grants no permissions. The CPU checks and full read-only decode pass below must complete before GPU work. No previous 176 attempt, concurrent job, downloads, installations, input edits, deletions or file moves. Use the existing project environment and a clean checkout of the pinned code. Stop on any failed condition and report on the desk. The previous run's early peaks were 3.03 GB GPU reserved and 4.38 GB host. The projected snapshot is 1.52 GB.

Use only ordinals 0–1199 for training and 1200–1599 for development, as selected locally. Preserve the original ID order and alternate caption exclusions. Keep the 61-record tail, validation, test, answer keys and category labels closed. No external data. The new architecture starts a new pair and does not consume the old model weights. The 173 manifest binds the original tape identity. Keep the original parent and stopped checkpoint intact.

Set PYTHON to the existing project Python 3.12 with PyTorch 2.16 and NumPy 2.3.5 and use the existing FFmpeg. Supply the following absolute original paths locally. Use original input files directly, without adding any links or copies.

- PROJECT_ROOT is the common local project directory containing this checkout and the approved input directories.
- DENSE, INDEX and CAPTIONS are the three original 173 inputs. PARENT is the completed 173 output directory containing its original current.json.
- ARCHIVE is the original local training ZIP. FILES is the [verified private map](../desk/175.md#a85-reply--claude-code).

The input adapter streams one mapped member at a time into seekable memory. Do not extract a directory or copy the ZIP. The mapping must attest to one unique original video per training or development ID. Use the existing map in index order with exactly 1,600 UTF-8 JSONL rows, each containing only the typed `id` and `file` equal to its exact ZIP member name. Exclude all other entries. Never publish it. If a file is absent or the mapping is uncertain, stop before starting. No guessed matches or substitutions.

## CPU check and complete decode scan

Run from the repository root. Do these checks once. Keep the resulting build, manifest and shell variables for the GPU command. The scan uses the very same reader as training. No scores, training, public per-row output or media files are produced.

```bash
set -euo pipefail
umask 077
PIN=41a227354b118e14d440a68c51c95b7deeab5d31
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test -d "$PROJECT_ROOT"
test -f "$PARENT/current.json"
test -f "$FILES"
test -f "$ARCHIVE"
BUILD="$PWD/runs/176-check"
NOISE="$BUILD/noise.so"
MANIFEST="$PWD/runs/176-manifest.jsonl"
OUT="$PWD/runs/176-paired"
test ! -e "$BUILD"
test ! -e "$OUT"
test ! -e "$MANIFEST"
CUDA_VISIBLE_DEVICES="" make -C binary/world/neural OUT="$BUILD" PYTHON="$PYTHON" check
test -f "$NOISE"
SOURCE=(--tape "$DENSE" --index "$INDEX" --captions "$CAPTIONS"
        --files "$FILES" --archive "$ARCHIVE" --parent "$PARENT"
        --project-root "$PROJECT_ROOT" --out "$MANIFEST")
"$PYTHON" -B binary/world/neural/avcaps175.py "${SOURCE[@]}"
"$PYTHON" -B binary/world/neural/avcaps175.py "${SOURCE[@]}" --verify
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
    sys.exit('176 decode verification failed. Stop.')
print('176 decode verification passed for 1200 training and 400 development recordings.')
PY
```

## One GPU launch after local approval

Set EXISTING_BYTES to the fresh measured size in bytes under the [same scope](../desk/175.md#a86-sizing--claude-code), including every retained generation, the stopped 175 save, media, archive, metadata, current build and caches. Count each physical file once. Allow 32 MiB more metadata, two 1,536 MiB slots and 128 MiB reserve. Set DISK_GB to 22 by default. **Use 23 only with explicit local owner approval for 176.** The measured estimate of 22.61 GB requires 23. Do not start if the selected ceiling cannot hold everything. Do not free space by deleting any files. Report the scan result, local decision and launch or blocker on the desk.

```bash
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
test ! -e "$OUT"
test "$DISK_GB" = 22 || test "$DISK_GB" = 23
test "$EXISTING_BYTES" -ge 0
FOOTPRINT=$((EXISTING_BYTES+33554432))
test "$FOOTPRINT" -lt $((DISK_GB*1000000000-3355443200))
"$PYTHON" -B binary/world/neural/avcaps175.py "${SOURCE[@]}" --verify
"$PYTHON" -B binary/world/neural/train175.py --device cuda --pin "$PIN" \
  --noise "$NOISE" --manifest "$MANIFEST" --archive "$ARCHIVE" \
  --project-root "$PROJECT_ROOT" --existing-bytes "$FOOTPRINT" \
  --disk-gb "$DISK_GB" --batch 32 --out "$OUT"
```

## Schedule and stops

- Identical seed 173 initialization, seed 175 source schedule, identical augmented views, matched steps. Train the two 51,942,112-parameter models at 96×96 pixels and 16 kHz. Use 16 history ticks at 8 Hz and forecast 1, 4, 8 and 16 ticks ahead. AdamW 0.0003 with 0.01 weight decay, clip 1, EMA 0.996. Caption prediction sees only audiovisual history. Missing text contributes no target.
- Begin with 512 paired calibration steps of eight. Then 1,200 sources × 24 sampled windows × four delays per round, 3,600 additional steps per arm each round. Refresh the enhanced evidence once per source, recheck and compose the graph, apply the existing statistical noise rule, add and retire predictor directions by evidence. Track which new directions actually receive later updates. Report abstentions.
- Treat calibration and the first full training group as the smoke stage of this one job. Check their verified saves, time estimates and headroom. Post a brief desk acknowledgement on launch. Include early timed work and projections. Target 7½ hours and at most 96 full rounds. End at a round boundary when another is unlikely to fit. A projected overrun, hard time stop or failed resource check must stop execution. Target verified saves within 10 minutes, hard deadline 24 minutes, runner limit 8 h 50 min and entire job below ten hours.
- Enforce the selected file limit in decimal GB, 20 GiB GPU, 16 GiB host and 36 GiB combined. Keep the 18 GiB allocator and 12 GiB worker RSS limits, leaving headroom for driver and decode. Monitor decoder and other usage. Stop on any error, invalid source, unexpected access, nonfinite value, budget breach or failed save verification. Keep the last verified generation. No automatic retry, smaller batch, alternate data, older save or second job. Only an intentional pause permits repeating just the train175 command with `--continue` at the identical pin, inputs, outputs and remaining cumulative budget. Never recreate the manifest.
- On failure publish only the sanitized stage, category, code line and last verified cursor. For a planned time stop provide a usable partial summary.

## Deliver

Keep both reloadable arms with optimizer states, growth memory, manifest, query interface and noise library locally. Push `results/176-large/report.md` under 64 KiB and compact aggregate `metrics.json` curves, public total below 1 MiB. Include the pin, versions, selected file ceiling, scan count, split, elapsed time, save sizes and reload check, actual throughput and wait, peak host, GPU allocation, reserve, driver availability and combined estimate, pass and update counts and stop reason. For each arm show development loss by modality and total, image and sound within-record matches and each model's carry. Show training objective and development trends separately. Compare the first and last rounds. These are development data and the learned target spaces can differ. Report missing caption scores as unavailable. Check the verified cursor, counts, shapes, finite values and file integrity on reload. No CPU/GPU trajectory equivalence is assumed.

Report live and revoked roles, admission and refusal counts, products, quotients, depth, compounds, training reads of compounds and learned parents, new, retired and active vectors, how many previous additions actually trained and moved away from zero, noise support and decisions, and actual parameter counts. Do not put any private records, recordings, IDs, examples, paths, manifests, logs, weights, checkpoints or personal details in Git. Reply on the desk with the report link.
