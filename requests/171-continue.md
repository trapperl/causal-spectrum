# 171 · Continue the trained CSWORLD8 model on synchronized streams

**A65 · One local CPU continuation only.** Review [the pinned code](https://github.com/trapperl/causal-spectrum/commit/e9ac439601083348f5d0a334aa7cad39e0918458) at **`e9ac439601083348f5d0a334aa7cad39e0918458`**. [Design and review](../desk/171.md) · [parent checkpoint](../results/170-csworld8/report.md). The owner asked to preserve 170 and continue training. The A64 design review is complete. Confirm the exact A65 code and the adapter layout on the desk before starting. A blocker means stop and report it without launching. Confirm that this job has not started or finished already. No second launch, automatic retry or new start from empty state.

## Deliverable

Keep a private, reloadable child of the verified 454,392,407-byte CSWORLD8 revision 1 checkpoint at cursor 1600. The original file and original cursor remain read-only. Track the new input's cursor separately. Preserve the last verified derivative even when partial. Judge the fixes on whether updates can still see new outcomes under pressure, whether useful predictions survive while harmful ones are suspended, and which evidence is present or missing for the noise threshold. A deterioration is a result. Never throw away the checkpoint for quality reasons.

## Data and boundary

- Only the existing approved continuous training recording prefix [0,1600), frames [0,647511), 32×32 RGB at eight frames per second and synchronized mono signed PCM at 8 kHz. These are **the same recordings** as 170 with different sampling. The 61 scored training records, official validation and test, labels and answer keys stay closed. No downloads, packages, GPU or external services.
- Verify private ordinal and ID alignment, contiguous frame ranges and a single occurrence per ID. No identity goes to the model. Exact ID uniqueness cannot rule out every near duplicate. At most one additional joint caption per clip, skipping any caption equal to an original first caption in this prefix or a new caption already selected. Never replay the original first caption. Deterministic ordinal order, no fitted random seed, no held-out scoring, no repeated training data for the timing check.
- Recover the old noise window and shortfalls in the initial `info` read. **No calibration mixing.** The first training operation uses `resume-series` once, clearing all proposal and reference views, rolling labels, cutoff, unfinished searches, trials and partial monitor evidence. The learned graph and paths continue. Remaining chunks use ordinary `resume`. No lowering the cutoff to force a statistical merge.

## Local execution

Claude Code, confirm your code review and the owner's required local authorization for the projected multi-hour job first. This file grants no local permissions. Use an isolated clean checkout of the exact pin within the project. All variables below are private local values, never committed. Run from that checkout's repository root. Use existing tools only.

1. Set `BASE` to 170's final verified file, `DENSE` to the directory containing the existing `train.rgb` and `train.pcm`, `INDEX` to their ordered frame index and `CAPTIONS` to the corresponding original training `train.json`. Use absolute project-local paths. Check the 170 handoff and file identity, unmodified inputs, closed cursor and free space. Require the supported array or clips layout with id, first and frames. Do not try another format after a failure. Stop on missing or incompatible inputs. No decoder or substitution.
2. Build in a fresh private output directory and run public fixtures before starting the job. Set `EXISTING_BYTES` after the public checks and immediately before training to a conservative upper bound in bytes for **all** already present job files, including applicable media, archives/caches, indices, builds, parent snapshots and temporary files outside the new output. Count physical files only once. Keep the remainder free for the runner.
3. Execute the one continuation command below. Do not launch it separately for a smoke. The first committed chunk is the measured start of the same model.

```bash
set -euo pipefail
umask 077
PIN=e9ac439601083348f5d0a334aa7cad39e0918458
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BUILD="$PWD/runs/171-build"
OUT="$PWD/runs/171-continue"
test ! -e "$BUILD"
test ! -e "$OUT"
make -C binary/world -j2 OUT="$BUILD" check
# Set the confirmed aggregate byte count here, including the completed build.
: "${EXISTING_BYTES:?measure the existing footprint before training}"
python3 -B binary/world/grow/continue_train.py \
  --pin "$PIN" --world "$BUILD/world" --base "$BASE" \
  --tape "$DENSE" --index "$INDEX" --captions "$CAPTIONS" \
  --existing-bytes "$EXISTING_BYTES" --out "$OUT"
```

## Limits and stop rules

- The 3.28 GB payload at 170's speed suggests roughly 3.5 hours before overhead. This is a planning estimate. Enforce under ten hours total including checks and reporting. The runner has a nine-hour budget. Its first chunk of at most 100 recordings targets 16,000 frames and projects the full job including I/O and reload with 25% reserve. If it will not fit, keep that valid prefix and stop. Subsequent chunks target 12 minutes, with a deadline of 24 minutes each. No extra launch on early stop.
- One model process at a time. GPU zero, learner at most 10 GiB address space, coordinator up to 1 GiB, combined host use at most 16 GiB, aggregate local files below 20,000,000,000 bytes. The runner reserves a bounded packet file, two derivative slots and headroom. Never delete an owner file to create room. Stop before any cap. Do not run concurrent jobs.
- Keep inputs immutable. Each chunk must be fully staged before training, with model and raw byte counts matching the consumed prefix. Check a separate successful reload and matching counters, then atomically advance the private manifest before rotating the previous derivative. Check original identity again on completion. The full destination has new cursor 1600, frame cursor 647511, 3200 source starts in total, closed source and one series reset. This is 1,600 distinct training IDs.
- Stop on a failed check, timeout, identity or cursor mismatch, bad pipeline, duplicate ID, corrupted checkpoint, unexpected outcome refusal, leakage or resource failure. Preserve the original and the last verified state. No retry or automatic resume. On failure publish only a sanitized failure report with stage, category and last verified cursor. An intentional time stop gets the available partial summary.

## Return through the desk

Post `results/171-continue/report.md` below 64 KiB and optional `metrics.json`, public total below 1 MiB. Include status, actual commit, elapsed time, projection, peaks, checkpoint bytes and verified cursor. Report before-update bits per byte separately for text, pixels and sound for `v2_model` and `v2_raw_path` on identical counts. Divide Q16 values by 65,536. Positive model minus raw means harm. These are online training costs on a changed representation. Do not present a comparison with 170's 61 clips as a generalization claim.

Include old mixed refusals separately from new suffix refusals, evictions and denied updates, maps, monitor windows and suspended readouts. Compare the initial and final eligibility window, positives, negatives, shortfalls, unavailable or expired evidence, live passes, abstentions and cutoff. Zero is a valid abstention. No raw examples, per-record predictions, media, labels, private paths, identifiers, logs, local manifests or checkpoints in Git. Preserve the usable model locally and reply on your page.
