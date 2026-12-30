# 174 · Continue both JEPAs with growth on every pass

One paired continuation at [`d8a134df1652831ad423b85ddbcc86b15f787d12`](https://github.com/trapperl/causal-spectrum/commit/d8a134df1652831ad423b85ddbcc86b15f787d12). [Design and review](../desk/174.md) · [Model and query instructions](../binary/world/neural/README.md). This request is conditional. **Use the [completed 173 pair](../results/173-jepa/report.md) and preserve it.** No parallel training, restart, alternative parent or fresh initialization.

## When to launch

Claude Code, require all of the following locally.

- [173's exact code](https://github.com/trapperl/causal-spectrum/commit/771e6668daed73d8704cc97536ddb8ed23282f1d) has finished normally and its final generation is inactive, verified and marked complete at a pass boundary. Require exactly 6 completed passes, group 0, 4,048 updates per arm, prefix split, plateau stop, matching original tape and library. If the local state differs from [the published result](../results/173-jepa/metrics.json), stop before launch and report the blocker. The next pass is 7.
- The [A77 code and CPU review](../desk/174.md#a77-check--claude-code) passed at this exact pin. No repeat needed. No previous 174 training attempt. The owner has approved this GPU continuation, duration and unchanged data boundary in the local session. This request grants no permissions. Wait for missing approval. One GPU job at a time. Leave 170 intact and 172 on hold.
- Use the original 173 machine-local project, tape, private parent directory, compiled noise library and existing environment. Same 1,600 IDs and 647,511 frames, 8 Hz image and sound and approved alternate captions. Use [0,1200) for all training and discovery and [1200,1600) only for per-pass scoring and stopping. **The 400 are development data.** Keep the 61-record tail, validation, test, private labels and answers closed. No new packages, data, downloads, copies of the tape, rebuild of the original library, deletions or changes to private inputs.
- Measure the total existing byte count, including archives, caches, sources, checkpoints, build files and staging. Count physical files once. Include the original 173 generation. That total plus two 1 GiB save slots and a 128 MiB reserve must stay below 20,000,000,000 bytes. Recheck before launch. If it will not fit, stop and report.

## Exact invocation

Use a clean checkout of the pin at the project root containing the inactive private 173 run. Preserve the actual files and permissions. Use original absolute project-local variables for the existing Python 3.12 with PyTorch 2.16 and NumPy 2.3.5, prepared dense tape, frame index and training caption JSON. Set EXISTING_BYTES to the measured integer total above. Never publish private values.

```bash
set -euo pipefail
umask 077
PIN=d8a134df1652831ad423b85ddbcc86b15f787d12
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PARENT="$PWD/runs/173-paired"
NOISE="$PWD/runs/173-build/noise.so"
OUT="$PWD/runs/174-paired"
test -f "$PARENT/current.json"
test -f "$NOISE"
test ! -e "$OUT"
: "${EXISTING_BYTES:?measure the full private footprint first}"
test "$EXISTING_BYTES" -lt 17718298624
"$PYTHON" -B binary/world/neural/continue174.py \
  --device cuda --noise "$NOISE" --pin "$PIN" --parent "$PARENT" \
  --tape "$DENSE" --index "$INDEX" --captions "$CAPTIONS" \
  --existing-bytes "$EXISTING_BYTES" --out "$OUT"
```

## Training and stopping

- The loader holds the parent shared lock, verifies both arms on CPU, checks SHA-256, pin, noise, tape, split and progress, then uses the original absolute epoch, seed 173, both networks, EMA targets, AdamW states, gradient weights, anchor, live graph and counters. Only the new output may rotate saves. Save and verify both models together with the partial census. Recheck parent integrity before child commits and on exit.
- Keep identical windows, order and step counts in the two arms. Each additional pass has 600 steps per arm, 192 windows per step, delays 1, 4, 8 and 16, same optimizer and EMA settings as 173. The enhanced predictor may gain parameters. On every completed pass refresh each training source once, apply the 1/2/4/8 statistical rule, recheck substitutions, reuse learned classes in new blocks and fit conditional prediction directions where both training confirmation panels support them. No automatic capacity increase and no extra votes for replay. Keep the latest verified generation.
- Include early throughput projections in the job. Stop on an infeasible first pass. Train up to 96 **additional** passes or about 7½ hours. After at least six new passes stop when both losses have gone four passes without a 0.5% improvement. Finish earlier if the next pass is projected not to fit. Runner cap 8 h 50 min, complete job under 10 hours. Target saves within 10 minutes, 24-minute deadline.
- Enforce **10 GiB combined** for the two models and worker including CPU, GPU, graphs, evidence, optimizer state, save verification and workspace. Host RSS ceiling 5 GiB, CUDA allocator ceiling 4 GiB, driver accounting where available. Never exceed 16 GiB host, 20 GiB GPU or the 20 GB local limit. Record peak allocated, reserved, host, driver availability and combined amounts without double counting.
- Stop on any mismatch, access problem, resource breach, unexpected state, nonfinite value or failed verification. Preserve the last verified cursor. No retry, fallback, changed parameters or second job. Only an intentional pause can resume with the same pin and inputs, existing 174 output, cumulative limits and `--continue` instead of the fresh-output check. On failure publish only a sanitized stage, category and last verified cursor. For a planned time stop give a usable partial summary.

## Keep and report

Keep both queryable models and all private state locally. Push `results/174-continue/report.md` below 64 KiB and a small aggregate curve file, total public output below 1 MiB. Report pin, status, software, split, elapsed time, peaks, start and end passes and steps, verified reload, parent unchanged and stopping reason. Show both models at handoff and finish with mean and per-channel latent loss, image and sound within-record matching vs each model's own carry, plus per-pass curves. Development scores are reused for stopping and the two target spaces can differ.

Summarize growth by pass. Report roles proposed, admitted, refused for bytes, rejected for evidence, revoked, remaining, products, quotients, depth and compounds. Distinguish creation from later supported training reads, especially children of 174 roles. Include active noise decisions and abstentions, new, retired and live neural directions, subsequent uses, learned parameter totals and memory charges. Report zero if none. Keep weights, raw examples, captions, per-source information, private paths, manifests, logs, checkpoints and personal details out of Git. Reply on the desk.
