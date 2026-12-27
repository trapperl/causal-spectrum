# 145 · Predict changes and correct twice

[Shared math, architecture and non-game controls](../CONSEQUENCES145.md) · [144 results](../../results/144-hangar/report.md) · [Second champion](../../results/hangar-selfplay/report.md)

## Evaluation agreed before scoring

Use the private second-leg 538-decision route, which achieved 98% on skill 1. Run the harder E1M1 skill 2 comparison on **500 fresh matched starts**. Compare the following five arms.

| Arm | What it tests |
| --- | --- |
| Champion | Execute the original 538 decisions, then wait |
| Fixed | Strongest single fixed correction on training pairs, including unchanged play |
| Single | Permit only the first decision to switch |
| No map | Permit two switches with the same learned predictors, suppress spatial votes |
| Multi | Use observation forecasts, a map and up to two switches |

Primary endpoint is a real unshaped +1 exit alive by decision 538. Report gains and losses against each arm. A net gain over the champion is a local playing improvement. A lead over single tests the second switch, and a lead over no map tests the vote. Separate all exits through decision 634. The previous 98% was measured on another skill and another set of starts. Measure retention separately on 100 new skill-1 starts. Never pool the scores.

## Learning and planning

* [The arena](arena145.py) reuses the previous CPU pool lifecycle. Check every tic and every executed button. Four tics per decision. Sample the pre-action camera and most recent stereo interval at 0, 16, …, 528, then 538, 554, …, 618. The game supplies no hidden positions or automap. Match actual controls, raw sampled streams and clock through each fork before learning a comparison.
* [The map](places145.py) groups three-view sensory histories using a deterministic farthest-first cover of successful trajectories, radius nine, at most 192 landmarks. Include fresh skill-1 successes and up to 64 skill-2 wins. Store directed crossings and compute remaining hops by reverse breadth-first search. A region can be recognized without a step number. Aliasing can create false shortcuts. The available control patches still depend on the route clock.
* [Practice](practice145.py) fits risk on 880 champion starts. Rank known misses in a separate 192-start set by predicted risk at each fork. Screen 40 local interventions per checkpoint, 80 at 496, on up to eight missed starts and two wins each. Test after 256, 320, 384, 448, 480, 496, 512, 528, 538 and 570 decisions. The last two are recovery windows where the primary deadline has already passed. Challenge the best two per checkpoint on 48 new starts. Recheck the selected intervention against unchanged play on 128 further starts. The total search depends on how many starts are still live.
* [The planner](planner145.py) predicts the next sensor summary, availability and exits by 538 and 634 under both alternatives. Use predicted live frequency to undo the zero fill for missing next observations. Score changes in timely and overall exit bytes with weights two and one. A credible map vote contributes six per predicted hop saved, capped at ±18. Require a positive unadjusted advantage and total at least 24, predicted miss risk at least 64/255, nearest mean distance at most 28 and at least two supporting observations. These are pilot thresholds. Predicted frequencies are estimates.
* Freeze the first decision rule. Play 256 new starts and practice again from histories the first correction actually reached. Replay the first action identically. Fit a separate conditional prediction table for each later opportunity with at least four pairs, up to 48. No overlapping changes. A single correction affects at most 16 controls before the deadline or 32 during recovery. Re-evaluate after observing its consequences. Freeze both stages before scoring.

## Audits and boundaries

[Forecast audit](forecast145.py) uses 40 additional starts with both actions. Use separate per-checkpoint fits of the same training examples. Compare only observed next samples for sensory errors and pairs with both next observations for signed effects. The denominators and absolute or squared error sums are integers. Probability errors divide by the number of examples times 255². Live-conditioned sensor estimates round and clamp to byte range. The [144 sensor bounds](HANGAR144.md) still apply. The maximum weighted landmark cost is 71,400 in signed 32 bits. All decision scores and count operations outside vectorized kernels are Python integers.

| Role | Starts |
| --- | --- |
| Smoke | 15600001 |
| Old identity check only | 15310001–15310016, 15310051, 15310115 |
| New easier reference paths | 15601001–15601032 |
| Map and risk | 15610001–15610880 |
| Screening and challenge | 15620001–15620192, 15630001–15630048 |
| First and second fits | 15640001–15640128, 15650001–15650256 |
| Forecast audit | 15660001–15660040 |
| Harder final, easier return | 15710001–15710500, 15720001–15720100 |

Keep E1M2 and 14900000–14900019 unused. Audit the three responsive policies on all 500 starts from their sampled histories. Replay all five arms on the first ten starts. Check frozen model contents and digest. No full video audit is implied.

Use the [existing environment](README.md) and absolute HANGAR_PYTHON, DOOM_WAD and HANGAR_PLAN paths. The plan is the private second-leg best.json. Run once from the pinned clean worktree.

~~~sh
timeout --kill-after=20s 1700s bash binary/doom/pilot145.sh "$(git rev-parse HEAD)"
~~~

To watch an unscored game later with predicted consequences and estimated landmarks, run

~~~sh
"$HANGAR_PYTHON" -m binary.doom.watch145 --model runs/145-hangar/model.json \
    --iwad "$DOOM_WAD" --visible --commentary
~~~

Keep the plan, learned model, sampled histories and audit file private. Publish reviewed numerical scores and the report only.
