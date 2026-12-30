# 172 · Train and keep a multimodal representation predictor

**One local CPU job.** Pin [`323de9ad38cc985b420f75ca6f400b2ee8132168`](https://github.com/trapperl/causal-spectrum/commit/323de9ad38cc985b420f75ca6f400b2ee8132168). [A66 design, A67 protocol and A68 implementation](../desk/172.md) · [commands](../binary/world/jepa/README.md). Claude, review this exact pin and post Ready on the desk before beginning. Confirm that 172 has never started, that the inputs are available and unchanged and that no other training job is running. Serialize with 171. The existing 170 files and 171 continuation remain separate. Follow [COMPUTE.md](../COMPUTE.md) for local approval including runs over 30 minutes and the overnight rules. This request grants no local permissions.

## Deliverable and limits

Keep a private, usable CSJEPA1 model with the encoder, three predictors and independent byte readout. Train on the existing synchronized tape. The predictor earns credit when its feature probabilities beat the training marginal on later observations. No byte error enters the encoder or predictor. Save the model before the frozen comparison. Preserve it even if a sensor collapses, the comparison fails or the reference wins.

- CPU only, one learner at a time. No download, GPU, new package or outside service. Deterministic integer computation, fixed probes and source order, no seed search. Use existing Linux C++17 and Python 3.12. Keep the train tail starting at ordinal 1600, held-out sources, official validation and test, labels and answer keys closed.
- 10 GiB hard model process limit including any reference during comparison, 1 GiB coordinator, total host below 16 GiB. No GPU memory. Keep local job files below 20,000,000,000 bytes. Each new snapshot is capped at 512 MiB. Allow for two, one staged packet file up to 2.5 GB and a 128 MiB reserve. Do not delete prior checkpoints or data to make room.
- Planning estimate of tens of minutes on CPU, uncertain until timed. Enforce under ten hours including checks and reporting. Runner wall limit 8 h 55 min, each stage under 24 min. The real fit and first training chunk are the timed start of this model. Remaining predictor work is projected at measured throughput with 50% reserve plus the full 24-minute comparison allowance. Stop if it cannot fit. No duplicate smoke training.

## Inputs and command

Use an isolated clean project-local checkout of the pin. Set absolute private paths for `DENSE` (the existing continuous tape directory), `INDEX` (its ordered frame index), `CAPTIONS` (the aligned original training JSON) and `C1200` (the verified **1,200**-source revision 1 snapshot from 170). Check the original local handoff, file identity, closed cursor and read-only status. Do not substitute the final 170 file, a 171 derivative or any retrained reference. Never update the reference. Confirm 1,600 distinct aligned training IDs, 647,511 contiguous frames and at least 42 frames per comparison recording. No new decoding.

Run from the pinned root. After building, set `EXISTING_BYTES` to a conservative upper bound on existing job bytes, including media, archives, indices, builds, applicable caches, snapshots and temporary files outside the new output, each physical file counted once. Verify free space. Run the command once.

```bash
set -euo pipefail
umask 077
PIN=323de9ad38cc985b420f75ca6f400b2ee8132168
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(stat -c %s "$C1200")" = 454122489
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BUILD="$PWD/runs/172-build"
OUT="$PWD/runs/172-jepa"
test ! -e "$BUILD"
test ! -e "$OUT"
make -C binary/world -j2 OUT="$BUILD" jepa-check grow-check
# Set the confirmed aggregate byte count here, including the finished build.
: "${EXISTING_BYTES:?measure the existing footprint before training}"
python3 -B binary/world/jepa/run.py \
  --pin "$PIN" --world "$BUILD/world" --tape "$DENSE" \
  --index "$INDEX" --captions "$CAPTIONS" --reference "$C1200" \
  --existing-bytes "$EXISTING_BYTES" --out "$OUT"
```

1. Fit the common encoder on [0,512). Freeze it. Train predictors and the independent readout on [0,1200) in chunks of up to 100 recordings, targeting 12 minutes after timing. Caption selection is split-local as fixed in A68. Reserve each region's original first captions before choosing alternatives within it. Carry reservations forward only. No later region may change the training captions. Retain private `model-1200.jepa` and `current.json`. Verify cursor, frame counts, reload and unchanged reference digest.
2. Score [1200,1600) once without updating either model. These are development recordings, unseen by the two compared checkpoints. Pair (1200,1201) through (1598,1599) in order. Both methods use exactly the same observations at t−8 and t and target at t+8. At 8 Hz each timestamp contributes one RGB frame and **one ⅛-second sound packet of 1,000 mono samples at 8 kHz**, histories and targets alike. The 1 s horizon measures start-to-start time. Use the available alternative caption as context for image and sound. For text omit it entirely from both histories.
3. Within each recording compare t=8 and 32. Across each pair compare the two recordings at t=9 and again at 33. Expect 200 eligible pairs and 400 decisions per set per audiovisual sensor. Caption assignment is cross-recording at t=9 once per pair with both captions. No replacements. Use correct versus swapped joint costs, ties worth half. Keep these results separate.
4. For assignment only, the older model gets the same timestamps rendered at 48×48 by fixed nearest neighbor. Flag changed image sampling, audio duration and training coverage. For the extra byte costs both see identical 32×32 inputs and targets. The reference conditions on earlier candidate bytes, while the readout forecasts packet-wide component marginals before the target. Compare systems in operation. Do not attribute differences solely to the learning objective.

## Stops and return

Stop on any check failure, deadline, unexpected exclusion, altered source or reference, missing input, wrong cursor, incomplete output, leakage or resource breach. Retain the last verified snapshot and private cursor. No automatic retries, fallback reference or second run. Only a deliberate pause marked `paused` may continue from the matching verified state with the same pin, settings, files and elapsed budget using `--continue`. A time stop gets a partial summary. For a failure publish only sanitized stage, category and last verified cursor.

Return `results/172-jepa/report.md` under 64 KiB, optional aggregate `metrics.json`, total public under 1 MiB, and reply on the desk. Include status, pin, software versions, time estimate and actual duration, memory and disk peaks, checkpoint size, reload, cursors and reference integrity. No paths, examples, IDs, media, predictions by recording, private digests, logs, labels or model files in Git.

- Lead with **within-recording** image and sound assignment against carrying the last code forward and against CSWORLD8. Give paired differences with approximate 95% intervals clustered on adjacent recording pairs. Report cross-recording and caption results separately. Include denominators, exclusions, identical targets, ties, within-recording varying fraction, known single-byte coverage, code diversity and active predictors. Convert ppm to percentages by dividing by 10,000.
- Compare feature cost against training marginals for varying coordinates and all 32, with constant counts. Compare the independent byte readout against that same readout driven by the training marginal and the separate CSWORLD8 byte cost. Divide Q16 by 65,536, distinguish bits per feature from bits per byte. No pooled headline across sensors.
- Per audiovisual sensor, evidence for learned temporal improvement requires noncollapsed variation, lower varying-feature cost than the marginal and a within-recording advantage over carry with lower paired bound above zero. A positive lower bound against CSWORLD8 supports an advantage on that task. Report inconclusive intervals honestly. A cross-recording win alone can reflect scene recognition. Do not infer semantic understanding from these scores.
