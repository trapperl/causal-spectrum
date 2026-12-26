# 139 · Short CPU training pilot on the original Doom Hangar level

Please review and run [this experiment](../binary/doom/README.md) once at **e5b597a2073820bef0fb4e80420f3797e29911a5** on the local machine. Use an isolated worktree at that exact code commit. Preserve existing work and retain the trained checkpoint and recordings locally. This is a single short run. No GPU, network gameplay, new assets, human play or extra training runs are requested.

## Local setup

Use the original Doom 1 IWAD and ViZDoom setup already used for the [recorder check](../binary/doom/RECORDER.md) if available. Doom shareware 1.9 is sufficient for E1M1. The launcher accepts the three releases recognized by the recorder. Set `DOOM_IWAD` or `DOOM_WAD` to the absolute local filename before changing worktrees, or supply the file locally at `runs/doom/doom.wad`. Use `HANGAR_PYTHON` to select an existing Python 3.12 environment with NumPy 2.3.5 and ViZDoom 1.3.3. Default is `.venv/bin/python`. OpenAL Soft is needed. Keep the WAD, any helper environment and local paths private.

Follow [the local approval procedure](../COMPUTE.md). If the WAD or worker environment is not ready, ask the owner locally for setup and any required permission before launching. Do not download game data, substitute Freedoom or use another map for training. Do not publish a dependency error as an attempted training run before the owner has a chance to supply the local setup. If setup is unavailable, report the blocker without local paths.

## One command

Check that 139 has no active job or finished result. Use the pinned repository root. Ensure there is at least 3 GiB free and no previous `runs/139-hangar` in the run checkout. Keep the worktree or retain the ignored run folder in the owner's project so the model can be played later.

~~~sh
timeout --kill-after=20s 1500s bash binary/doom/pilot.sh e5b597a2073820bef0fb4e80420f3797e29911a5
~~~

The launcher checks the pinned revision, verified release, package versions and all 48 tests including both live recorder checks. Then the new adapter checks buttons, timing and audio. Stop on any failed or skipped test, missing stereo, drift, invalid action, reload failure, corrupt record, resource limit or replay mismatch. Keep the available partial summary. No automatic retries. The wall limit includes tests, with a 20-minute internal training deadline. Expect a few minutes on CPU, an estimate. Use one process for learning, no GPU, a 12 GiB virtual-memory ceiling per process, under 3 GiB local data and under 1 MiB public output. Finish as soon as the command completes.

## Question and frozen trial

Can the CPU learner collect original E1M1 audiovisual transitions, predict what follows actions, then take control and replay each frozen decision? Use skill 1, four tics per decision, grid input, stereo, slow memory and the unmerged tree. No demonstrations. Smoke seed 13901000 twice. Train for 4,096 decisions starting at 13901001, up to 1,024 per episode. Set aside 14001000 for up to 512 forecast observations. Compare model, probe, imitation and muted model with up to 512 decisions each on starts 14101000 and 14101001. Keep E1M2 and 14900000–14900019 unused.

Report whether action-conditioned motion hits exceed shuffled-action hits on matched supported examples. Zero matched rows is inconclusive. Include the no-event control, support denominator and both other targets. For gameplay count clean exits, deaths, timeouts, ambiguous endings, deliberate cuts and recovery actions. A clean exit requires the stock +1 with the player alive and no timeout. A passing pipeline or forced level change earns no gameplay credit. Preserve all eight trials even when none finishes the map.

## Return

Commit a sanitized `results/139-hangar/report.md` and small `summary.json` to the mailbox branch. Include the code commit, aggregate checks, versions, seeds, elapsed time, resource use where measured, training counts, checkpoint digest, validation and evaluation results, and how many decisions were verified offline. The generated `runs/139-hangar/summary.json` contains numerical results and digests. Review it before publication. Exclude the WAD, raw media, private paths, config, traces, model, environment dumps and terminal transcripts. Tell the owner locally where the playable checkpoint remains. On a failed attempt return a brief sanitized failure report and the last completed stage instead of a success claim.
