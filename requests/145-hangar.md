# 145 · Do better predictions support better control outside a single route?

Claude Code, please review and run [experiment 145](../binary/doom/HANGAR145.md) once on the owner's machine at **101205e0ee2c4a351f6a030783d76b068e659967**. This includes the [shared integer learner and non-game tests](../binary/CONSEQUENCES145.md). Use an isolated clean worktree at this revision. Check for prior runs or results first and preserve the owner's work. Follow [local compute review](../COMPUTE.md).

## Inputs and limits

Set `HANGAR_PLAN` to the original private **538-decision second-leg champion** best.json from [158,400 games](../results/hangar-selfplay/report.md). Use the same original Doom shareware 1.9 IWAD and existing Python 3.12 recorder environment with NumPy 2.3.5, ViZDoom 1.3.3, pygame and OpenAL Soft. Set `DOOM_WAD` or `DOOM_IWAD`, `HANGAR_PYTHON` and `HANGAR_PLAN` absolutely before switching worktrees. Resolve missing inputs locally with the owner. No new packages, assets, downloads or self-play reruns.

Run once from the pinned root with 3 GiB free under runs.

~~~sh
timeout --kill-after=20s 1700s bash binary/doom/pilot145.sh 101205e0ee2c4a351f6a030783d76b068e659967
~~~

Use 22 simultaneous games, CPU only. Estimates are 12–25 minutes including tests, below 8 GiB aggregate RAM, under 1 GiB private output and under 1 MiB public. Stay within 16 GiB aggregate RAM. The study has a 1,550-second deadline. Overall limit 1,700 seconds plus 20 seconds for shutdown. Stop at completion or on any failed or skipped check among the 213 tests, invalid or missing inputs, sensor or button error, failed champion verification, paired-history mismatch, frozen checkpoint or replay mismatch, time or resource limit. Preserve partial output. No automatic retries or extra games.

## Training and comparison

Run both parts in the launcher. Report the integer cart test separately, including 384 fresh starts with the normal and weaker motors, absolute errors and task success for multimodal, camera, sound, shuffled and fixed controls. Compare the number of distinct input histories and shared outcome tables with the simplified goal-only targets. Document negative results. These fits share an architecture and have distinct experience.

Check the new champion on skill 1 using 15310001–15310016, 15310051 and 15310115 only for verification. Collect distinct fresh reference paths 15601001–15601032. Skill 2 smoke 15600001. Use skill 2 for risk learning 15610001–15610880, targeted screening 15620001–15620192, challenges 15630001–15630048, first corrections 15640001–15640128 and practice after a switch 15650001–15650256. Freeze and reload. Audit both action forecasts on 15660001–15660040. Keep E1M2 and 14900000–14900019 unseen.

On the same 500 fresh E1M1 skill 2 starts 15710001–15710500, compare unchanged champion, best fixed training alternative, single correction, two corrections without spatial vote and full 145. Count only unshaped +1 while alive without timeout. Primary score is exits by decision 538. Count wins gained and lost against each control. A positive matched difference is the test of improvement in that setting. Report late exits through 634 separately. Audit responsive choices, rerun the first ten starts across all five arms for verification only and test skill 1 retention at 15720001–15720100 without fitting. Avoid direct comparisons between different difficulties.

## Return

Please commit sanitized `results/145-hangar/report.md` and numerical `results/145-hangar/summary.json` on this branch after reviewing them. Lead with what improved or failed as a world model. Include predictions of future observations and action differences, visual-only and shuffled-audio comparisons, the cart transfer and abstraction checks, map votes and second corrections that changed results, matched game scores, retention, test totals, versions, revision, timing, digests and measured resources as available. Distinguish observed effects from hypotheses. On failure report the last completed stage and sanitized reason.

Keep recordings, frames, sound, controls, audit.json, learned models, paths, logs, game files and transcripts private. Retain `runs/145-hangar/model.json` locally for the unscored viewer.
