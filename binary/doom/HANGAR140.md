# 140 · Can the player follow a demonstrated exit on Hangar?

[Experiment 139](README.md) · [Route memory](navigation.py) · [Controller](model.py) · [Comparison](study140.py) · [Launcher](pilot140.sh)

A wall and an exit panel can share the same ten brightness bins. In 139 the route bonus can then select USE repeatedly and suppress recovery. The [synthetic regression](test_navigation.py) gives both pictures the same coarse key and checks the resulting actions over 100 decisions.

## Three changes

1. **Match recent views and actions.** Store an ordered sequence of local brightness and texture summaries with the actual buttons from one successful training episode. Each live view uses a 16 by 8 grid from the upper 160 rows. Compare the current view and up to three prior views with each candidate sequence, weighted 8, 4, 2 and 1. Each past button mismatch adds 12 to its corresponding past view error. Each view error is an integer mean of clipped absolute differences, with twice the weight on brightness. Acquire a match at current error at most 9 and context cost at most 10.
2. **Test the expected successor.** After a route action, prefer its predicted next view only if the executed buttons agree, the view error is at most 14 and it is within 6 of the best visual match. Any live frame after a predicted exit contradicts it. Block a missed link for 12 decisions, doubling up to 192 on repeated misses, and penalize reacquisition. Evidence is private to the current episode. With no match, fall back to the existing audiovisual forecast policy with the coarse exit bonus disabled.
3. **Finish recovery.** A missed exit, an unexpected turn away from a strong match, stalls, short cycles, repeated forecast failures or repeated unsuccessful search can trigger a fixed sequence. Release USE, reposition or undo a turn according to the trigger. Finish the sequence before considering another route action. A visually stationary demonstration can extend the stall limit from five to twenty decisions to allow door waits. The thresholds and escape moves are supplied rules. Report their contribution.

The 139 tree, its delayed forecasts and the route memory use integer operations. The controller sees RGB, stereo and past buttons. It has no coordinates, map data, game variables, elapsed demonstration index or future test observations. It can select a demonstrated action directly. A success with this memory may reflect close imitation of a single run. The model's captions report observable matches, forecasts and actions.

## Matched test

Use the owner's explicitly selected local 551-decision exit on the same IWAD, E1M1, skill 1. [The importer](demo140.py) accepts a human recorder pair or its private archive. Older imports omit player identity, so the operator must select the known file. Keep the original and the idle recording untouched. Use a fresh output directory.

Train the 139 tree with that one run and 4,096 practice decisions in blocks of at most 1,024, starting at seed 13901001. Smoke seed 13901000 twice. Keep 14001000 for 512 forecast checks. Copy the resulting checkpoint and fit the 140 route from that same demonstration before any gameplay checks. Both learners use the same practice episodes. Freeze both models. A separate calibration plays the recorded buttons at the demonstration seed and compares corresponding RGB frames. Calibration earns no test credit.

| Group | Seeds | Start |
|---|---|---|
| Original comparison | 14500001, 14500002 | Normal |
| Fresh comparison | 14510001, 14510002 | Normal |
| Recovery check | 14510001, 14510002 | One forced left or right turn respectively |

Run 140, 139 and open-loop button playback on every row. Playback waits after the last button. All arms use four individual tics per decision to match the recorder. Any forced action counts toward the 5,250-decision cap. Keep E1M2 and 14900000 through 14900019 untouched.

Only the stock +1 at an actual terminal with no death or timeout counts as an exit. Report the three groups separately, including every failure. A normal-start exit with the same inputs as playback establishes execution of the demonstration. A turned-start exit with changed actions where playback fails provides evidence for feedback on this map, including the supplied recovery rules. Two such checks cannot establish transfer. Count attempted exit links, misses on live frames, completed recovery sequences and changes relative to the fixed controls. Check every decision against its recorded sensors with a fresh controller. All diagnostic numbers are computed after play.

## Local use

Use the recorder's existing Python 3.12 environment with NumPy 2.3.5, ViZDoom 1.3.3, pygame and OpenAL Soft. Set `HANGAR_PYTHON`, `DOOM_WAD` and `HANGAR_DEMO` to the absolute local files. From a clean checkout at the reviewed code revision run the launcher once.

~~~sh
timeout --kill-after=20s 1500s bash binary/doom/pilot140.sh "$(git rev-parse HEAD)"
~~~

Keep the entire ignored `runs/140-hangar` directory local. The playable checkpoint is `model.json`. The matched 139 control is `baseline/model.json`. Review only the numerical `summary.json` for release. To watch a fresh unscored run later, use a new output directory.

~~~sh
"$HANGAR_PYTHON" -m binary.doom play --model runs/140-hangar/model.json \
    --visible --commentary --seed 14520001 --out runs/watch-140
~~~
