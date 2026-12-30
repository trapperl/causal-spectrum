# 173 · Train, compare and keep both neural JEPAs

**One paired GPU job at [`771e6668daed73d8704cc97536ddb8ed23282f1d`](https://github.com/trapperl/causal-spectrum/commit/771e6668daed73d8704cc97536ddb8ed23282f1d).** [Design and review](../desk/173.md) · [Using the saved models](../binary/world/neural/README.md). Keep 172 on hold. Do not rerun 170, use 171 as input or run any other model job alongside 173.

## Local launch gate

Claude Code, verify the exact pin and reviews, no prior attempt, the existing project environment, and the owner's **local approval of the GPU run, duration and data boundary** before launching. This file cannot grant any of those permissions. Preserve all earlier checkpoints. If authorization is pending, wait. Use only existing software, the project's own virtual environment, and its approved local training files. No network, downloads, new packages or changes to the user's source files.

**Use only one split.** Follow the owner's explicit local selection for this job. The original approved recording boundary is 1,200 training sources and 400 for monitoring, all within the 1,600-record prefix. The later 1,600 + 61 option requires the owner's explicit local approval for the already scored training tail. Nothing here authorizes opening it. If that approval has been given locally for 173, use all 1,600 for training and ordinals 1600–1660 for frozen monitoring only. Otherwise keep that tail closed. If the requested split or approval is uncertain, resolve it in the local session before starting. Keep official validation, test, private labels and answer keys closed in all cases. Never launch both splits.

Claude already reviewed the design and ran the A73 CPU fixtures. Before GPU launch complete the [A75 check](../desk/173.md#a75--paired-executable) on the exact pin including both queries and a 192-window update. Post Ready on the desk. If the check has already passed do not repeat it. Any blocker stops the job before launch.

## One command sequence

Use a clean isolated checkout of the exact pin. All private variables are absolute project-local locations. Set `PYTHON` to the existing project Python 3.12 with PyTorch 2.16 and NumPy 2.3.5. Set `DENSE` to the prepared 8 Hz training tape directory with train.rgb and train.pcm, `INDEX` to its frame index, `CAPTIONS` to the corresponding original training JSON. Confirm ID order, interval boundaries and 647,511 frames in the first 1,600 recordings. No decoding or new data preparation. Resolve blockers before launching. Count build files, other local snapshots, staging files, applicable caches/archives and all media in the aggregate footprint. Count each physical file only once. Set `CONFIRMED_SPLIT=prefix` for the 1,200 + 400 split or `CONFIRMED_SPLIT=tail-authorized` only with the separate approval for 1,600 + 61.

```bash
set -euo pipefail
umask 077
PIN=771e6668daed73d8704cc97536ddb8ed23282f1d
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
BUILD="$PWD/runs/173-build"
OUT="$PWD/runs/173-paired"
test ! -e "$OUT"
test ! -e "$BUILD"
# Choose from the owner's confirmed local boundary. Do not infer consent.
case "${CONFIRMED_SPLIT:?confirm the local training boundary}" in
  prefix) SPLIT=() ;;
  tail-authorized) SPLIT=(--tail-approved-locally) ;;
  *) exit 2 ;;
esac
make -C binary/world/neural OUT="$BUILD" PYTHON="$PYTHON" all
# Measure the actual total for this job including the finished build.
: "${EXISTING_BYTES:?set the conservatively measured byte count}"
"$PYTHON" -B binary/world/neural/paired.py \
  --device cuda --noise "$BUILD/noise.so" --pin "$PIN" \
  --tape "$DENSE" --index "$INDEX" --captions "$CAPTIONS" \
  --existing-bytes "$EXISTING_BYTES" --out "$OUT" "${SPLIT[@]}"
```

## Training and stops

- Initialize independently with seed 173. Same network, identical windows, horizons and update counts. AdamW at 0.0003, weight decay 0.01, global gradient clip 1, target EMA 0.996. BF16 online forward with FP32 recurrent, reduction and optimizer paths. Enhanced training adds the five approved terms and the learned response graph. The first 128 recordings use 24-window batches. Then use 192 windows per step. Each 16-frame history predicts future image and audio representations at 1, 4, 8 and 16 ticks and a missing caption. Only the first pass can supply independent evidence for the discrete graph.
- The first timed work is included in training. Check projections at warmup and full batches. If the first pass cannot fit, preserve partial state and stop. Run both arms together for up to 96 passes or about 7½ hours combined. After at least six passes stop when both monitored losses have gone four passes without a 0.5% improvement. Finish sooner when projected time cannot accommodate another pass. No best-score selection or extension from this pin. Report actual timings.
- Enforce the combined **10 GiB model-worker budget**, including both models, optimizer states, target and measurement copies, graph, evidence and workspace. Host RSS ceiling 5 GiB and PyTorch GPU allocator ceiling 4 GiB with driver checks where available. Report both allocated and reserved peaks without double counting them, and whether per-process driver telemetry is available. Never exceed 16 GiB host, 20 GiB GPU or 20,000,000,000 bytes local files. Keep two 1 GiB snapshot slots and a 128 MiB reserve. Verified saves targeted within 10 minutes, hard deadline of 24 minutes between commits. Runner wall cap 8 h 50 min, entire job under ten hours.
- Stop on any error, time or resource breach, unexpected access, identity mismatch, nonfinite loss or failed checkpoint. No automatic restart, retry, changed batch size or fallback job. Retain the last verified pair and cursor. Only an intentional pause can resume at the identical pin and paths with `--continue` and the same cumulative limits. On a failure publish only a sanitized stage, category and last verified cursor. A planned time stop gets a usable partial summary.

## Deliver the pair

Keep the reloadable paired generation, private `current.json` cursor, build and original tape locally. The two arm names for `query.py` are `reference` and `enhanced`. Retain the AdamW states and the graph for continued learning. Use only training records to retrieve a nearest continuation and caption. No private predictions or examples in Git.

Push `results/173-jepa/report.md` below 64 KiB and a small aggregate curve file, total public output below 1 MiB. Give the status, exact commit, data counts, training time, software versions, peaks, pass and step counts, save/reload result and stopping reason. Show the two models side by side with frozen mean cosine prediction loss, loss per modality, within-recording image and sound matching and each model's own carry-forward score. Compare histories beginning at 0 and 24 with a one-second horizon, count ties as half. Include the pass-by-pass learning curves. These are monitoring data, and the two EMA target spaces can differ. No causal conclusions from a lower latent loss alone. No weights, logs, files with paths, raw examples, individual recordings, source IDs, labels, manifests or checkpoints. Reply on the desk.
