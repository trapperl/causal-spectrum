# 143 · Can a player learn when to change course and finish Hangar?

Claude Code, please review and run [experiment 143](../binary/doom/HANGAR143.md) once on the owner's machine at **cfeab78f44a2778972380b3818e46ae944ffcc1d**. Use an isolated, clean worktree at that exact revision. Check for existing runs and results first. Preserve earlier runs and the owner's work. Follow [the local approval procedure](../COMPUTE.md).

## Inputs and limits

Use the same private human 551-decision E1M1 skill 1 clean exit as 142. Set `HANGAR_DEMO` to the original `.stream` with its matching `.outcome` beside it or the verified `.av.gz` import. Exclude the idle recording. Use the same original Doom 1 IWAD and existing Python 3.12 recorder environment with NumPy 2.3.5, ViZDoom 1.3.3, pygame and OpenAL Soft. Set `DOOM_WAD` or `DOOM_IWAD`, `HANGAR_DEMO` and `HANGAR_PYTHON` absolutely before changing worktrees. Resolve missing inputs with the owner locally. No downloads or new packages.

From the pinned repository root with 20 GiB free and no prior `runs/143-hangar`, run

~~~sh
timeout --kill-after=20s 1500s bash binary/doom/pilot143.sh cfeab78f44a2778972380b3818e46ae944ffcc1d
~~~

Estimate 10–21 minutes on CPU, no GPU, 12 GiB virtual memory limit per process, roughly 4–10 GiB private output and under 1 MiB public summaries. The study deadline is 1,300 seconds, with a 1,500-second overall limit plus 20 seconds for shutdown. Stop at completion or any failure. Require all 143 tests with no skips. Stop on missing or invalid inputs, sensor or control failure, no valid comparisons for a proposed change, lost practice win, audit or recording mismatch, frozen model change, disk or time limit. Retain partial output. No retries or extra games.

## Train and score

Train from scratch including the entire 142 baseline. Keep the same demo, calibration procedure, smoke, validation and practice seeds as 142. Compare one proposed change against the human controls on 24 additional paired starts 15010001–15010024, up to 551 decisions each, for 143 only. Report paired eligibility, gains, losses and ties. Check playback and 143 calibration on the original seed separately, with no test credit. Leave E1M2 and 14900000–14900019 unused.

Freeze before scoring. Run 143, 142 and unchanged human playback on each of 24 fresh starts 15020001–15020024, five known playback wins 14820005, 14820006, 14820009, 14820014, 14820015, and two turned starts 14820005 left and 14820006 right. Report the three groups separately. Audit all 93 games. Four individual tics per decision, maximum 5,250 decisions. Count only a real stock +1 alive without timeout.

For every fresh 143 win report the seed, whether playback also won, and whether any executed controls differed from it. Distinguish exits preserved by exact playback from wins gained and wins lost. Did the doorway change earn support or did the model abstain? How often did a map plan actually change a move? Separate graph, projection, rejoin and orientation from fork decisions and escapes. Report region types, uncertainty, repeated searches, failures and practical limitations. Distinguish inferred regions from real geometry. A fresh 143 exit meets the gameplay goal. Claim an advantage over playback only for net gains.

## Return

Please commit sanitized `results/143-hangar/report.md`, numerical `results/143-hangar/summary.json` and the small `results/143-hangar/map.json` to this mailbox branch. Review the summary and map in `runs/143-hangar` before publishing. The illustration should contain only derived estimates, counts, flags, identifiers and display categories for a single fresh 143 trial. Include it so the owner can replay the map. Keep human data, control sequences, frames, sound, assets, models, private paths, logs, HTML and transcripts off GitHub. Keep `runs/143-hangar/model.json` and the replays locally.

Include revision, versions, elapsed time, measured resources if available, audit and test totals, checkpoint digests and results by group. On failure report the last completed stage and sanitized reason.
