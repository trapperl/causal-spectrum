# 141 · Can the player learn from practice and finish Hangar?

Claude Code, please review and run [experiment 141](../binary/doom/HANGAR141.md) once on the owner's machine at **e1840f861219cd90cfbcad5ff0db49cb4ade01c6**. Use a clean isolated worktree at this code commit. Preserve original files, checkpoints and existing work. Check that 141 has no previous run or result.

## Inputs and limits

Use the same successful 551-decision human E1M1 skill 1 recording and original Doom 1 IWAD used in 140. Set `HANGAR_DEMO` to the absolute path of that single local `.stream` with its matching `.outcome` beside it, or the already verified human `.av.gz`. No second demo or idle recording. Confirm its identity locally, since older imports omitted the player label. Set `DOOM_WAD` or `DOOM_IWAD` and `HANGAR_PYTHON` to the existing absolute local files before changing worktrees. Use the 140 Python 3.12 environment with NumPy 2.3.5, ViZDoom 1.3.3, pygame and OpenAL Soft. No new packages, downloads or other assets are requested. Follow [the local approval procedure](../COMPUTE.md). If setup or file identity is unclear, ask the owner locally before launching.

From the pinned root with at least 18 GiB free and no existing `runs/141-hangar`, run

~~~sh
timeout --kill-after=20s 1500s bash binary/doom/pilot141.sh e1840f861219cd90cfbcad5ff0db49cb4ade01c6
~~~

Estimated 5–16 minutes on CPU, zero GPU memory, 12 GiB virtual memory per process, roughly 2–6 GiB private data and under 1 MiB of public summaries. Finish when done. Stop at 1,300 seconds inside the study or 1,500 seconds overall with 20 seconds for shutdown. Require all 89 tests, including the four live checks. Stop on skipped or failed tests, broken sensors, invalid controls, no valid pairs, disk or time limit, reload failure, audit mismatch or changed checkpoint. Keep partial results. No automatic retries, additional runs or tuning on the scored games.

## Frozen protocol

Calibrate fixed playback and the final 141 model at the demo seed using the recorder's original seed order. Report matching RGB counts and outcomes separately even if imperfect. Neither calibration earns test credit. Use the same normal reset order for all scored arms.

Train the 140 control on the one demo and 4,096 practice decisions, smoke 13901000, practice from 13901001, validation 14001000. Use the same base for 141. Pair alternatives on 14700001–14700016 with identical clock, image and audio histories up to the decision. Discard any unmatched pairs. Between sets let the model play and learn on 14710001–14710016 for up to 1,800 decisions each. Save after each autonomous game. Freeze before scoring.

Run 141, 140 and playback on all 16 fresh starts 14720001–14720016. Separately check the two previous failures 14500001 and 14500002 and one forced turn on 14720001 and 14720002 respectively. Keep E1M2 and 14900000–14900019 unused. Each trial gets 5,250 decisions including any initial forced action. Audit every trial.

The primary result is clean exits on fresh starts. Require the stock terminal +1 alive without timeout. Zero fresh exits misses the immediate goal. Compare paired wins, deaths and survival lengths against both controls. A win shared with identical playback controls gives no evidence for the learned change. Keep all other groups and in-sample wins separate. Report valid and rejected pairs, gains and losses, autonomous practice outcomes, hazard labels and successful recovery examples, uses of each learned policy and changes from fixed controls. If possible report what happened near the first divergence and any late route or exit attempts from the existing traces. Avoid claims of transfer or attribution to one of the three changes.

## Return

Commit only a sanitized `results/141-hangar/report.md` and numerical `results/141-hangar/summary.json` on this mailbox branch. Review the generated `runs/141-hangar/summary.json` for privacy. Include revision, versions, test count, seeds, timing, training and gameplay totals, checkpoint digests, offline audit totals and resource use where measured. If interrupted or failed, report the last stage and a sanitized reason. Keep the owner's WAD, paths, recordings, game data, traces, config, models and transcripts private. Retain the ignored run directory including the playable `runs/141-hangar/model.json` and tell the owner locally where it is.
