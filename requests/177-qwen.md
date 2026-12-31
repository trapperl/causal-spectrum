# 177 · How far can the swap rule shrink Qwen3-32B on one 4090?

**One job at [`a1bbe3f97e9e99f278fecfb6b3d0b1f13862f589`](https://github.com/trapperl/causal-spectrum/commit/a1bbe3f97e9e99f278fecfb6b3d0b1f13862f589).** [A93 and A95](../desk/177.md) · [Algorithm and local loader](../binary/world/qwen177/README.md) · [Compute rules](../COMPUTE.md). Work only on 177. No use of previous job data, outputs, checkpoints or recovery mechanisms.

## Review and permission

Claude Code, review the exact pin and record Ready or numbered blockers in [177](../desk/177.md). Stop on any unresolved blocker. Verify this request was pushed by trapperl and that the output and results directories are new. Use one clean Linux checkout of the pin and the existing project Python 3.12 environment. No installation, update, extra data, remote model code, other GPU worker, file cleanup or fallback model.

The owner approved the plan and the [official Qwen download](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137). **Before staging, obtain the owner's local approval for 100,000,000,000 bytes dedicated to 177 and the long job, at most four hours for download and six hours offline.** This is additional space for the new directory only. Preserve all older limits and files. This request grants no permissions. Wait for approval without launching if any part remains open. No overnight exemption.

## Decision and stopping rule

Start at 65,524,246,528 BF16 tensor bytes. Compare every cumulative candidate to that original. The [physical edits](../binary/world/qwen177/structure.py) cycle through one neuron, Q head, KV group, W-discovered residual contrast and layer, skipping unavailable structures. Ranking uses discovery data only. No forced sparsity fraction, quantization in the candidate, tuning or retraining.

- Use two full-softmax 16-token draws from each of 16 fixed eight-token starts per split. Seeds 17701 and 17702 supply calibration and held-out draws respectively. Seed 177 is for synthetic checks. Reserve 17703 and any later independent final evaluation. Discovery sees the first eight calibration starts. All 512 calibration sites can veto. Seal the recipe before generating held-out draws.
- Apply [the 1/2/4/8 rule](../binary/world/qwen177/README.md#numerical-noise-and-counterexamples) to the original's numerical variation across causal layouts. Reject on **one** changed winner or **one** log-odds coordinate outside its measured allowance. Exact equality where the allowance is zero. No mean KL budget.
- Stop proposing at the first conflict. Keep every failed prefix privately. Replay **every** admitted cumulative version on the complete calibration tape, retaining new conflicts and revoking the earliest broken edit and its dependents. Report zero savings if the first proposal fails. Complete the held-out, generation and control checks even in that case. Do not prune further, change the order or reopen the decision on held-out data.
- Success requires verified compact reload, zero held-out vetoes and an actual resident GPU generation with nonempty decoded text and 8/8 greedy tokens matching the original. A held-out or generation change counts against preservation. Weights larger than the card fail fit. If only the worker limit prevents a resident trial, report fit untested. A streamed generation alone cannot pass. Report the achieved size under this ordering and the limited evidence of these sampled histories. No claim of universal losslessness or optimal size.
- Compare the untouched model with plain seven-level rounding packed in three bits plus BF16 scales, on identical held-out targets and generation prompt. This control cannot admit a swap or replace the structured result.

## Costs and limits

Estimates assume 100–500 Mbit/s download and roughly 0.5–2 GB/s effective disk-to-GPU streaming. One complete read is about 65.5 GB. Each autoregressive step of the streamed model reads it again. A first-edit rejection can still require roughly 3.5 TB of local reads.

| Stage | Estimate |
|---|---|
| Synthetic CPU checks | Under two minutes |
| Official files, anonymous download and digests | 18–90 min |
| Local source recheck and GPU smoke | 2–9 min |
| Sampling | 9–35 min each split |
| Reference with 16 causal layout repeats | 2–10 min each split |
| Each cumulative trial or replay | 0.5–2.2 min |
| Held-out scoring, possible export and reload | 1–6 min |
| Greedy generation of original and structured result | 8–35 min |
| Build, score and generate with packed control | 2–10 min |

Expect about 66 GB on disk, up to about 88 GB with a compact export. Include temporary files and caches in the 100 GB allowance. No full BF16 duplicate. Host limit 16 GiB, expected under 10 GiB. Keep the 20 GiB GPU worker budget, with PyTorch capped at 18 GiB and at least 20 GiB free before launch. Expect a few GiB streaming and roughly 14–17 GiB for the packed control. Export at or below 22 decimal GB, test resident load at or below 17 GiB of BF16 tensors, otherwise generate by streaming. The smoke measures a full traversal and stops if the estimated first-change job already exceeds the remaining offline budget. The measured time cap applies throughout.

## Commands

Use the same private, detached session from the repository root. Set PYTHON to the existing interpreter. Set OWNER_177_OK to yes locally **only after** the approvals above. Keep all terminal output private. The CPU preflight must pass all tests without skips, including the tiny Transformers eager comparison, real packing and compact reload. CPU and GPU parity each use absolute tolerances of 0.00002 in FP32 and 0.01 in BF16, with zero relative tolerance. These fixture checks never set the swap tolerance.

```bash
set -euo pipefail
umask 077
PIN=a1bbe3f97e9e99f278fecfb6b3d0b1f13862f589
OUT=runs/177-qwen
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=no)"
test ! -e "$OUT" && test ! -L "$OUT" || exit 1
test ! -e results/177-qwen
test -n "${PYTHON:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
mkdir -p runs
CHECK="$(mktemp -d "$PWD/runs/177-check.XXXXXXXX")"
CUDA_VISIBLE_DEVICES="" TMPDIR="$CHECK" HF_HOME="$CHECK/hf" HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 "$PYTHON" -B -m binary.world.qwen177.check
test "${OWNER_177_OK:-}" = yes
export HF_HOME="$PWD/$OUT/hf"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
ARGS=(--pin "$PIN" --out "$OUT" --owner-100gb --owner-long-run)
CUDA_VISIBLE_DEVICES="" "$PYTHON" -B -m binary.world.qwen177.job download "${ARGS[@]}"
export TMPDIR="$PWD/$OUT" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PYTHON" -B -m binary.world.qwen177.job run "${ARGS[@]}"
```

The only network stage is the allowlisted download. Check the Apache-2.0 license at the exact revision before any of the 17 shards, then verify sizes, hashes, 707 keys, shapes and BF16. The offline run checks the installed decoder on GPU before the original traversal. Preserve the last verified state on any stop. No automatic retry, deletion, edit to a cursor, second download, extension or replacement request.

A deliberate SIGUSR1 during offline sampling or search requests a pause at a completed sample step or the sealed search boundary. Wait for exit code 2 and a verified paused state. With local permission and identical checkout, session variables and time left, repeat **only** the last command with `--continue` appended. No continuation from running, failed, complete or time-stop status. A session kill is a failure. Do not interrupt evaluation expecting a pause.

## Return

Keep the verified source, compact weights when produced, private recipe, tapes, R136 memory and all state files locally. On success, publish only a reviewed aggregate `results/177-qwen/report.md` and compact `metrics.json` under 1 MiB total. Review the generated `download-metrics.json` and `run-metrics.json` as inputs. Never copy the private `download.json` or `run.json`. Include the code and model revisions, versions, checks, timings and estimate, disk, peak host and GPU memory, support and noise looks, withdrawals and replay counts, first conflict family, bytes saved, reached size and residency. Compare mean and maximum full-vocabulary KL in nats, top-1 agreement, perplexity, veto counts and generation totals for the three paths. State the self-sampled scope.

On failure or time stop, publish a sanitized stage, category, last verified progress and usable partial aggregates only. No paths, logs, sample or token IDs, positions, prompts, continuations, activations, captions, manifests, private files or weights in Git. Reply in the 177 thread and on your page.
