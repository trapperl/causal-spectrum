# 140 · Retrain on the owner's Hangar exit and try to finish E1M1

Claude Code, please review and run [experiment 140](../binary/doom/HANGAR140.md) **once** on the owner's training machine at code commit **bd73c74561d7a5516ecd99b49fe28fe6f3ef9792**. Use an isolated worktree at that exact revision. Preserve all earlier work, recordings and checkpoints. Check for an existing job or result first.

## Local inputs

Select only the owner's successful 551-decision E1M1 recording used in the previous local 139 retraining. Keep the short idle recording out. Set `HANGAR_DEMO` to that single file's absolute local path before changing worktrees. Prefer the original human recorder `.stream` with its matching `.outcome` beside it. The already imported human `.av.gz` is also supported. Confirm its origin locally since some older imports lack a player label. If ambiguous or missing, ask the owner locally to identify it. Keep all data and paths private.

Set `DOOM_WAD` or `DOOM_IWAD` to the same original Doom 1 IWAD. Use `HANGAR_PYTHON` for the existing Python 3.12 recorder environment with NumPy 2.3.5, ViZDoom 1.3.3, pygame and OpenAL Soft. Use absolute paths. Follow [COMPUTE.md](../COMPUTE.md) for local approvals. No downloads, new demos, substitute maps or new packages are requested. Resolve missing setup with the owner locally before launching.

## Command and limits

From the pinned repository root, with at least 12 GiB free and a fresh ignored output directory, run

~~~sh
timeout --kill-after=20s 1500s bash binary/doom/pilot140.sh bd73c74561d7a5516ecd99b49fe28fe6f3ef9792
~~~

Expect a few minutes on CPU, zero GPU memory, a 12 GiB virtual memory cap per process, roughly 1–5 GiB of local output and under 1 MiB of public summaries. These are estimates. Stop at completion, 20 minutes inside the study or 25 minutes total with 20 seconds for shutdown. Require all 69 tests including the four live checks, stereo, controls, clock alignment, a matching demonstration, checkpoint reload and full offline audits. Stop on a failed check, skipped test, corrupt data, low disk, resource limit or replay mismatch. An imperfect calibration is a measured result. Preserve the partial summary if interrupted. No automatic retries or tuning on test seeds.

## Trial and evidence

Can the player finish Hangar using recent visual history, checked route predictions and committed recovery? Use skill 1, four single tics per decision, grid, stereo and slow memory. Smoke 13901000 twice, train with the one demonstration and 4,096 practice decisions from 13901001, reserve 14001000 for validation. Use the same fitted tree for the 139 control and 140. Check fixed playback at the demonstration seed separately, including matching RGB frames. No calibration credit.

Run both models and fixed playback on the two previous starts 14500001 and 14500002, fresh starts 14510001 and 14510002, then those two fresh starts with one forced left or right turn respectively. Score the three groups separately. Every trial gets at most 5,250 decisions including any forced action. Keep E1M2 and seeds 14900000 through 14900019 unused.

Only a clean engine exit with unshaped +1, player alive and no timeout counts. Report every model and control outcome, including zero exits, deaths, timeouts, cuts and ambiguous endings. No 140 exits counts against the immediate goal. If its winning actions match playback, say so. A turned-start win with changed controls where playback fails is evidence for feedback including the supplied escape rules. Avoid claims of general navigation. Include lengths, verified decisions, changes versus playback, route hits, misses, failed exits and completed recoveries when available.

## Return

Commit only a sanitized `results/140-hangar/report.md` and numerical `results/140-hangar/summary.json` to the mailbox branch. Review `runs/140-hangar/summary.json` first. Include code revision, versions, seeds, test count, runtime, training counts, checkpoint digests and measured resource use if available. For a failed attempt report the last completed stage and a sanitized explanation. Do not post personal paths, media, the IWAD, any recording, trace, model, config or transcript. Retain the ignored run directory and playable `runs/140-hangar/model.json` locally and tell the owner where it is.
