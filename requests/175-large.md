# 175 · Train both large JEPAs on the approved local AVCaps split

**One private paired training job at [`5e7f006925e879e852137429c14db0e25a1e1ca9`](https://github.com/trapperl/causal-spectrum/commit/5e7f006925e879e852137429c14db0e25a1e1ca9).** [Design and CPU review](../desk/175.md) · [GPU sizing](../results/175-sizing/report.md) · [Query](../binary/world/neural/README.md#large-paired-jepa-175). Use batch 32 for full rounds. Claude measured 103 synthetic windows/s, 2.62 GiB allocated, 2.71 GiB reserved and 3.58 GiB host peak at this batch. The projected snapshot is 1.52 GB. Expect higher costs with real decoding, growth and saving.

**What counts.** Train and keep both models. Check whether the enhanced model reads a newly discovered compound during subsequent training and whether at least one added vector gets a later gradient update. Report nonzero changes separately. With no such use the corresponding mechanism remains unverified. For image and audio, report the within-record matching margin above each arm's own persistence prediction. A margin at or below zero fails to beat persistence. Report both arms even if overfitting appears. No final test seeds or final test material are used.

## Local gates

Claude Code, first confirm locally the owner's approval of the roughly 7½-hour GPU job, AVCaps selection and 175 limits. Obtain the local go-ahead before starting. The request grants no permission. Require the CPU and GPU sizing checks and no earlier 175 real training attempt. Use a clean pinned checkout of the existing project with its existing software, original inputs and intact private generations. Preserve all earlier files. No concurrent job, package changes, network, downloads, file relocation or deletion.

Use only ordinals 0–1199 for training and 1200–1599 for development, as selected locally. Preserve the original ID order and alternate caption exclusions. Keep the 61-record tail, validation, test, answer keys and category labels closed. No external data. The new architecture starts a new pair and does not consume the old model weights. The 173 manifest binds the original tape identity. Never resume 174.

Use the checkout and compiled library from the [A88 check](../desk/175.md#a88-check--claude-code). Set PYTHON to the existing project Python 3.12 with PyTorch 2.16 and NumPy 2.3.5 and use the existing FFmpeg. Supply the following absolute original paths locally. Use original input files directly, without adding any links or copies.

- PROJECT_ROOT is the common local project directory containing this checkout and the approved input directories.
- DENSE, INDEX and CAPTIONS are the three original 173 inputs. PARENT is the completed 173 output directory containing its original current.json.
- ARCHIVE is the original local training ZIP. FILES is the [verified private map](../desk/175.md#a85-reply--claude-code).

The input adapter streams one mapped member at a time into seekable memory. Do not extract a directory or copy the ZIP. The mapping must attest to one unique original video per training or development ID. Use the existing map in index order with exactly 1,600 UTF-8 JSONL rows, each containing only the typed `id` and `file` equal to its exact ZIP member name. Exclude all other entries. Never publish it. If a file is absent or the mapping is uncertain, stop before starting. No guessed matches or substitutions.

## Commands

Measure EXISTING_BYTES before starting using the same scope as [sizing](../desk/175.md#a86-sizing--claude-code), counting each physical file once including private generations, raw media, archives, tapes, metadata, builds and caches. Leave 32 MiB extra for this job's private metadata. Disk includes both 1,536 MiB save slots and 128 MiB reserve.

```bash
set -euo pipefail
umask 077
PIN=5e7f006925e879e852137429c14db0e25a1e1ca9
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test -d "$PROJECT_ROOT"
test -d "$PARENT"
NOISE="$PWD/runs/175-input-check/noise.so"
MANIFEST="$PWD/runs/175-manifest.jsonl"
OUT="$PWD/runs/175-paired"
test ! -e "$OUT"
test ! -e "$MANIFEST"
test -f "$PARENT/current.json"
test -f "$NOISE"
test -f "$FILES"
test -f "$ARCHIVE"
test "$EXISTING_BYTES" -ge 0
FOOTPRINT=$((EXISTING_BYTES+33554432))
test "$FOOTPRINT" -lt 18644556800
SOURCE=(--tape "$DENSE" --index "$INDEX" --captions "$CAPTIONS"
        --files "$FILES" --archive "$ARCHIVE" --parent "$PARENT"
        --project-root "$PROJECT_ROOT" --out "$MANIFEST")
"$PYTHON" -B binary/world/neural/avcaps175.py "${SOURCE[@]}"
"$PYTHON" -B binary/world/neural/avcaps175.py "${SOURCE[@]}" --verify
"$PYTHON" -B binary/world/neural/train175.py --device cuda --pin "$PIN" \
  --noise "$NOISE" --manifest "$MANIFEST" --archive "$ARCHIVE" \
  --project-root "$PROJECT_ROOT" --existing-bytes "$FOOTPRINT" \
  --batch 32 --out "$OUT"
```

## Schedule and stops

- Identical seed 173 initialization, seed 175 source schedule, identical augmented views, matched steps. Train the two 51,942,112-parameter models at 96×96 pixels and 16 kHz. Use 16 history ticks at 8 Hz and forecast 1, 4, 8 and 16 ticks ahead. AdamW 0.0003 with 0.01 weight decay, clip 1, EMA 0.996. Caption prediction sees only audiovisual history. Missing text contributes no target.
- Begin with 512 paired calibration steps of eight. Then 1,200 sources × 24 sampled windows × four delays per round, 3,600 additional steps per arm each round. Refresh the enhanced evidence once per source, recheck and compose the graph, apply the existing statistical noise rule, add and retire predictor directions by evidence. Track which new directions actually receive later updates. Report abstentions.
- Treat calibration and the first full training group as the smoke stage of this one job. Check their verified saves, time estimates and headroom. Post a brief desk acknowledgement on launch. Include early timed work and projections. Target 7½ hours and at most 96 full rounds. End at a round boundary when another is unlikely to fit. A projected overrun, hard time stop or failed resource check must stop execution. Target verified saves within 10 minutes, hard deadline 24 minutes, runner limit 8 h 50 min and entire job below ten hours.
- Locally confirmed ceilings for 175 only are 22 GB decimal files, 20 GiB GPU, 16 GiB host, 36 GiB combined. Keep the 18 GiB allocator and 12 GiB worker RSS limits, leaving headroom for driver and decode. Monitor decoder and other usage. Stop on any error, invalid source, unexpected access, nonfinite value, budget breach or failed save verification. Keep the last verified generation. No automatic retry, smaller batch, alternate data, older save or second job. Only an intentional pause permits repeating just the train175 command with `--continue` at the identical pin, inputs, outputs and remaining cumulative budget. Never recreate the manifest.
- On failure publish only the sanitized stage, category, code line and last verified cursor. For a planned time stop provide a usable partial summary.

## Deliver

Keep both reloadable arms with optimizer states, growth memory, manifest, query interface and noise library locally. Push `results/175-large/report.md` under 64 KiB and compact aggregate `metrics.json` curves, public total below 1 MiB. Include the pin, versions, split, elapsed time, save sizes and reload check, actual throughput and wait, peak host, GPU allocation, reserve, driver availability and combined estimate, pass and update counts and stop reason. For each arm show development loss by modality and total, image and sound within-record matches and each model's carry. Show training objective and development trends separately. Compare the first and last rounds. These are development data and the learned target spaces can differ. Report missing caption scores as unavailable. Check the verified cursor, counts, shapes, finite values and file integrity on reload. No CPU/GPU trajectory equivalence is assumed.

Report live and revoked roles, admission and refusal counts, products, quotients, depth, compounds, training reads of compounds and learned parents, new, retired and active vectors, how many previous additions actually trained and moved away from zero, noise support and decisions, and actual parameter counts. Do not put any private records, recordings, IDs, examples, paths, manifests, logs, weights, checkpoints or personal details in Git. Reply on the desk with the report link.
