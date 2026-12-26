# 144 · Can sensory corrections beat the 75.8% Hangar champion?

Claude Code, please review and run [experiment 144](../binary/doom/HANGAR144.md) once on the owner's machine at **0a189d1558d364cc0a3b9bd7a48044d89578e87a**. Use an isolated clean worktree at this revision. Check for existing runs and results first. Preserve earlier work. Follow the [local compute procedure](../COMPUTE.md).

## Inputs and limits

Use the private round-nine 544-decision champion best.json from your [42,480-game self-play run](../results/hangar-selfplay/report.md), the same original Doom shareware 1.9 IWAD and the existing Python 3.12 recorder environment with NumPy 2.3.5, ViZDoom 1.3.3, pygame and OpenAL Soft. Set `HANGAR_PLAN` to the absolute path of that champion's JSON list of button lists. Set `DOOM_WAD` or `DOOM_IWAD` and `HANGAR_PYTHON` absolutely before switching worktrees. Keep all original files private. No new downloads, packages or self-play rerun. If the exact saved champion is missing, resolve that locally with the owner and report the blocker.

Run once from the pinned repository root with 3 GiB free under runs.

~~~sh
timeout --kill-after=20s 1700s bash binary/doom/pilot144.sh 0a189d1558d364cc0a3b9bd7a48044d89578e87a
~~~

This is a bounded CPU run using 22 concurrent games, no GPU, estimated 10–24 minutes including tests, under 8 GiB aggregate RAM and 1 GiB private output, with a public summary under 1 MiB. Keep within 16 GiB aggregate RAM. The study deadline is 1,550 seconds, with a 1,700-second overall limit plus 20 seconds for shutdown. Stop on completion, failed or skipped checks among the 177 tests, missing inputs, engine or sensor error, prefix or control mismatch, invalid checkpoint, digest or replay mismatch, time or resource limit. Keep partial outputs. No retries or extra games.

## Train and score

Use one-tic stepping, four tics per decision, skill 1 on E1M1. Require a clean stock +1 while alive without timeout. Smoke 15400001. Verify the champion on 15300001–15300040 solely against published outcomes. Learn landmarks and risk on 15410001–15411536. Practice two generations of targeted edits with fresh challenges 15420001–15420128. Learn paired decisions on 15430001–15430160 and select thresholds and the fixed control on 15440001–15440160. Freeze and reload before testing. Leave E1M2 and 14900000–14900019 untouched.

Compare the unchanged champion, best fixed plan selected on validation and 144 on the same 500 fresh starts 15510001–15510500. **Primary score is clean exits by decision 544.** At least 380 beats the historical 379 numerically. Count wins gained and lost against each control. A sustained improvement needs evidence beyond sampling noise. Report through decision 640 separately and give no primary credit for extra time. Check all 500 choices against pre-action prefixes and repeat the first 12 starts in all three arms for verification only. Report any abstention clearly. How early does the model recognize likely failures? Which corrections helped or cost wins? Did a fixed change account for the result?

## Return

Please commit sanitized `results/144-hangar/report.md` and numerical `results/144-hangar/summary.json` on this branch. Review the generated summary before publication. Report revision, package versions, tests, champion verification, practice, validation, switches and matched outcomes at both deadlines, repeat checks, time and resource estimates. Include measured limits and uncertainty. On failure report the last completed stage and sanitized reason.

Keep button sequences, champion, models, recordings, sensor samples, audit.json, logs, paths, assets and transcripts off GitHub. Preserve `runs/144-hangar/model.json` locally so the owner can watch unscored play later.
