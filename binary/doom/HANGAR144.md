# 144 · Can the player improve on a 75.8% Hangar route?

[The parallel search](../../results/hangar-selfplay/report.md) turned one human recording into a 544-decision sequence that finished 379 of 500 games. In [143](../../results/143-hangar/report.md), 20 of 22 fresh losses followed the recording until it ran out. Here we learn to spot trouble while there is still time to correct it.

## What counts

Freeze before the first test. Run three players on the same 500 new E1M1 starts, skill 1. Use the original self-play champion, the best single fixed alternative on validation (possibly the original again), and 144. All get the same 640-decision cap. A shorter sequence idles to the cap. Stop each game at a terminal event. Only a clean stock +1 while alive and within time counts.

* **Primary.** Count exits by decision 544 inclusive. At least 380 of 500 beats the historical figure numerically. Report wins gained and lost against the champion on these same starts. More gains than losses is the test of a net advantage here. Also compare against the selected fixed alternative to isolate the value of choosing from observations.
* **Recovery.** Repeat the counts through 640. Separate exits during these 96 extra decisions. They earn no primary credit.
* Report both comparisons even if the policy abstains. A small lead in a single sample is weak evidence. This measures one map and one difficulty. It cannot establish general Doom navigation.

## Five changes

1. **Motor memory.** Keep the owner's private 544-control best.json as the default. Check length and reproduce the first 40 published outcomes solely for compatibility. No old result enters the model. The controller receives the offset and past and current sensor samples. The runner keeps the seed and ending private from it.
2. **Sight and sound.** Collect 1,536 complete practice outcomes. Every 16 decisions, read 32 patch brightnesses, three color means and five stereo features from RGB and the preceding four tics of PCM. A three-sample history weights recent observations 4, 2 and 1. Use upper-screen pixels only. All games use four single-tic engine calls per decision unless a terminal occurs first.
3. **A map along the route.** [Landmarks](landmarks144.py) estimates progress among 34 ordered landmark signatures learned from the lower medians of winning observations. Match short paths allowing holds, skips or a restart. A small gap between the best and second-best location signals ambiguity. Estimate the chance of missing the exit by 544 from the nearest same-time histories including ties. The map represents progress along this route, without absolute coordinates or knowledge of walls. It replaces the roaming graph for this experiment. Measure 70% risk alerts on the unchanged champion after scoring.
4. **Practice corrections.** [The search](practice144.py) tests [short edits](edits144.py) after 64, 128, 192, 256, 320, 384, 448, 496 and 528 decisions, plus recovery sweeps at 544. A correction and its baseline must match in clock, sampled raw RGB and PCM, and executed buttons through the choice. A switch commits once for the rest of the game. At 544 a live player has already missed the primary goal. The end view can guide a last recovery.
5. **Repeated improvement during training.** In each of two generations, propose 12 alternatives per fork. Screen on up to 12 missed starts and four wins from the map set. Challenge the two strongest per fork and any incumbent on 64 new starts. Favor finding recoverable misses by weighting gains twice as much as losses during discovery only. Keep incumbents on ties and save the winning plans from both rounds locally. Refine the retained parents in round two. No test-time updates.

## Learning the choice

Use 160 independent training starts to measure each finalist against unchanged play. [The controller](reflex144.py) compares the local history, predicted failure risk, landmark lag, visual mismatch and ambiguity with those paired examples. Use up to 15 close comparisons plus ties within distance 66. Value a timely win at three, a late win at one and other outcomes at zero. Require enough examples with positive differences, more gains than harms and positive total value. Unfamiliar inputs abstain.

Choose the risk threshold (40, 55, 70 or 85%) and minimum support (1, 2 or 3 gains) on 160 separate validation starts. Include abstention as a candidate. Compare whole-policy results by net wins at 544, then at 640, then fewer lost wins and fewer changes. Validation uses the observed outcome of the first selected continuation on the same prefix. This works because the player can switch only once. Also select the strongest fixed alternative by the same two deadlines, including unchanged playback. Test all three in the live simulator after a checkpoint round trip.

| Purpose | Starts |
| --- | --- |
| Sensor check | 15400001 |
| Champion verification only | 15300001–15300040 |
| Learning the map and screening edits | 15410001–15411536 |
| Two challenges | 15420001–15420128 |
| Paired training | 15430001–15430160 |
| Validation | 15440001–15440160 |
| Frozen comparison | 15510001–15510500 |

Leave E1M2 and 14900000–14900019 untouched. Reproduce all policy choices from pre-action prefixes and rerun all three arms on the first 12 test starts to check outcomes and digests. This verifies sampled sensors and actual actions, without a full image recording. Keep the seed-level outcomes in the numerical summary. Exclude route files, controls, frames, audio, logs and models from publication.

## Implementation and arithmetic

[The arena](arena144.py) runs isolated CPU processes with ordered results. Model operations use integers, including random proposal selection, ranking, comparisons and medians. Pixel and PCM differences widen before arithmetic. A patch sum is at most 102,000 and the stereo difference sum at most 2,520 × 65,535. The weighted three-observation cost is at most 71,400. A three-view path costs at most 32,400. NumPy sums and distance arithmetic use signed 32 bits or wider. Risks, validation counts and comparisons use Python integers. Simulator, display and elapsed-time measurements are external to the policy.

Use the existing [recorder environment](README.md). Set absolute paths for HANGAR_PLAN (the exact private round-nine best.json), HANGAR_PYTHON and DOOM_WAD. From a clean worktree at the reviewed code revision, run once.

~~~sh
timeout --kill-after=20s 1700s bash binary/doom/pilot144.sh "$(git rev-parse HEAD)"
~~~

The pilot saves private generation plans and the frozen model under runs/144-hangar. To watch one separate unscored game later, the [viewer](watch144.py) can print the estimated landmark, risk and evidence behind a correction.

~~~sh
"$HANGAR_PYTHON" -m binary.doom.watch144 --model runs/144-hangar/model.json \
    --iwad "$DOOM_WAD" --visible --commentary
~~~
