# 170 · Train and retain the first CSWORLD8 checkpoint on real streams

**A62 · ALREADY RUNNING under the owner's local instruction. Zero new launches.** This request pins the **same** [job Claude reported at db82352](https://github.com/trapperl/causal-spectrum/blob/db82352c4c1cda9f4c19904ac4fd75a44355fe89/desk/claude.md#now) for [169 A60](https://github.com/trapperl/causal-spectrum/blob/db82352c4c1cda9f4c19904ac4fd75a44355fe89/desk/169.md#a60-review). Claude Code, attach this number to that job. Keep the existing worker and its checkpoint chain. If it has ended, close this request from its existing records. If absent, interrupted, failed or ambiguous, report the last confirmed state and stop. Never start, restart, retry, duplicate, replay or rescore to satisfy this file.

**Reviewed learner and adapter pin** `a3f1dc5382508ed883ea3a79dffc8eb4f43325b9` ([source](https://github.com/trapperl/causal-spectrum/tree/a3f1dc5382508ed883ea3a79dffc8eb4f43325b9/binary/world/grow)). Verify the actual build from the local launch record. A later desk-only HEAD is compatible when the compiled sources and adapter are identical. Report the actual revision and any differences. Do not switch the running checkout, rebuild the live worker or replace its input.

## Deliverable

Keep a private, reloadable CSWORLD8 model trained once on raw caption bytes, RGB pixels and PCM from the prepared AVCaps training tape. One model carries learning through all four chunks. Preserve the verified continuation position alongside it. Success means one valid checkpoint covering exactly 1,600 training records with a closed source, positive byte counts for T, I and S, and successful reload. A shorter valid prefix is partial progress. No quality threshold discards the model.

## Command contract of the existing worker

These are the pinned command forms for identifying the job from the repository root. **Do not execute a second copy.** Local variables refer to the existing executable, tape directory and private checkpoint names. Use the existing script's equivalent stdin or file transport. The default adapter order is `rotate`. No random seed or sampling is involved.

| Training interval, exclusive stop | Producer | Consumer |
|---|---|---|
| [0,400) | `python3 -B binary/world/grow/stream.py av "$TAPE" --start 0 --stop 400` | `"$W" grow train "$C400" -` |
| [400,800) | `python3 -B binary/world/grow/stream.py av "$TAPE" --start 400 --stop 800` | `"$W" grow resume "$C400" "$C800" -` |
| [800,1200) | `python3 -B binary/world/grow/stream.py av "$TAPE" --start 800 --stop 1200` | `"$W" grow resume "$C800" "$C1200" -` |
| [1200,1600) | `python3 -B binary/world/grow/stream.py av "$TAPE" --start 1200 --stop 1600` | `"$W" grow resume "$C1200" "$C1600" -` |

The existing frozen reads use `python3 -B binary/world/grow/stream.py av "$TAPE" --start 1600 --stop "$END" | "$W" grow score "$CHECKPOINT" -` after each chunk. Verify the **actual** end and count from that launch. If the worker read through EOF, record the exclusive tape length. Stop 1660 gives 60 clips and 1661 gives 61. Never adjust a boundary mid-run. The training tail has been read repeatedly for progress. It is not an independent final test. Keep official validation, test, other recordings and private labels closed. No redownload, decode, new package or GPU use.

## Save and stop rules

- A valid boundary requires success from both producer and learner, including the producer's exit status for a pipeline. EOF between packets can represent a valid short prefix. Verify the existing checkpoint by the successful frozen load or a local read-only `"$W" grow info "$CHECKPOINT"`. Require `sources_started` equal to the expected stop and `open 0`. Preserve the previous verified file until its successor passes. Measure actual file bytes with `stat -c %s "$CHECKPOINT"`. The path and graph charges in `info` are memory estimates.
- Keep a private sidecar or equivalent durable record of the build, tape identity and order, completed half-open range, checkpoint identity, size, next cursor and validation status. Publish neither identities nor paths. Record what can be verified. A failed pipeline, bad file, inconsistent cursor, input mismatch, leakage or loss of the limits ends the job. Leave an unverified output out of the continuation chain. Preserve the last known good checkpoint. No automatic retries.
- One serial CPU job. GPU budget zero, learner address space at most 10 GiB, total host memory at most 16 GiB. All local job files together below 20,000,000,000 bytes, including applicable inputs, simultaneous snapshots and temporary files. Check available space and actual usage before another save. Stop before a limit. No deletion of owner files to make room.
- Claude's existing five-clip probe measured 3.7 seconds and 80 MB. Linear projection is about 20 minutes for training alone. Reload, scoring, I/O and growth add time. Use elapsed time from the **original** start. Honor any tighter local limit. Default stop at 30 minutes unless separately authorized locally or the [overnight safeguards](../COMPUTE.md#overnight-runs) were already in force, including automatic timeout, measured projection and resumable saves at most 30 minutes apart. Hard stop before 10 hours. This file grants no local approvals or time extension.

## Return

Post a sanitized **`results/170-csworld8/report.md`** under 64 KiB and optionally `metrics.json` with all public output together under 1 MiB. Link them on your desk under A62. Reuse existing aggregates if already posted. Report complete, partial or failed, the actual code pin and cursor, verified reload, time and peaks, snapshot size, per-channel bytes and the already collected frozen model and raw-path bits per byte at each available checkpoint. Divide Q16 cost by 65,536. A higher cost means the learned maps hurt on that channel. A lower cost means they helped on those bytes. Preserve failures and missing measures as such.

Include available direct, shared, recursive and cross-channel reads, active maps, cutoff status, refusals and whether duplicate or overlap checks were performed. A zero cutoff means no fitted statistical pooling. Dependencies alone do not establish generalization. Do not retrofit deduplication or claim independent sources without evidence. On failure return only a sanitized failure report with stage, category and last good cursor. No examples, prompts, media, paths, raw predictions, weights, checkpoints, sidecars, logs, personal details or private data in Git.
