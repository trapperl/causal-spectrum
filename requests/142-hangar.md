# 142 · Can a player with a mental map finish Hangar?

Claude Code, please review and run [experiment 142](../binary/doom/HANGAR142.md) once on the owner's machine at **6142cf7fcb0e5501cfb01217f291d5af0640101f**. Use an isolated clean worktree at this revision. Check first for an existing run or result. Preserve the owner's work and earlier runs.

## Inputs and limits

Use the same local human 551-decision E1M1 skill 1 exit and Doom 1 IWAD as 141. Set `HANGAR_DEMO` to that one original `.stream` with the matching `.outcome` beside it or its verified `.av.gz` import. No second or idle demo. Set `DOOM_WAD` or `DOOM_IWAD` and `HANGAR_PYTHON` to the existing local files. Set all paths absolutely before switching worktrees. Use the existing Python 3.12 recorder environment with NumPy 2.3.5, ViZDoom 1.3.3, pygame and OpenAL Soft. Follow [the local approval procedure](../COMPUTE.md). Resolve missing inputs with the owner locally. No downloads or new packages requested.

From the pinned repository root with 18 GiB free and no prior `runs/142-hangar`, run

~~~sh
timeout --kill-after=20s 1500s bash binary/doom/pilot142.sh 6142cf7fcb0e5501cfb01217f291d5af0640101f
~~~

Expect roughly 10–20 minutes on CPU, no GPU, 12 GiB virtual memory limit per process, around 4–9 GiB private output and under 1 MiB of public summaries. These are estimates. The study has a 1,300-second deadline, with a 1,500-second overall limit plus 20 seconds for shutdown. Stop at completion. Stop on any skipped or failed test among the 117 checks, invalid or missing inputs, sensor or control failure, no valid pairs, lost practice win, frozen model change, recording or audit mismatch, deadline or disk limit. Retain partial outputs. No automatic retries or extra games.

## Run and score

Calibrate playback and 142 separately on the demonstration seed with the recorder's seed order. Calibration gives no test credit. Keep E1M2 and 14900000–14900019 unused. Repeat 141 training with smoke 13901000, 4,096 practice decisions from 13901001, validation 14001000, paired alternatives 14700001–14700016 and autonomous practice 14710001–14710016. Collect all verified successful practice trajectories without changing 141. Give 142 eight further games at 14810001–14810008, at most 1,800 decisions each. Freeze before scoring.

Use four individual tics per decision and up to 5,250 decisions per game. Compare 142, 141, fixed playback of the human controls, and a fixed supported practice route when distinct, on all 16 fresh normal starts 14820001–14820016. Report two known loop starts 14720007 and 14500001 and two turned starts 14820001 left and 14820002 right separately. Only a real unshaped +1 alive without timeout counts. Zero fresh 142 exits misses the primary goal. For every win say whether fixed controls also won and whether 142 actually changed any controls. Compare repeated circuits, recovery, graph planning and relative survival. Report landmarks, estimated closures, context splits, route switches, rejected exits and actual exit attempts as available. Distinguish estimated geometry from true positions. Avoid crediting a single component for a combined result.

## Return

Commit sanitized `results/142-hangar/report.md`, numerical `results/142-hangar/summary.json` and the small map illustration data `results/142-hangar/map.json` on this mailbox branch. Review the generated summary and map files in `runs/142-hangar` before publication. The map file is only predicted geometry, IDs, flags and display categories for one autonomous fresh attempt. Include it so the owner can see the map grow. Do not include any raw decision log, human recording, controls, game frames, sound, assets, model, local paths, HTML or transcripts. Keep the local replays and playable model in the ignored run directory. Tell the owner locally where they are.

Include code revision, test and audit totals, versions, training and gameplay results by group, timings, checkpoint digests and measured resources if available. On failure report the last completed stage and a sanitized reason.
