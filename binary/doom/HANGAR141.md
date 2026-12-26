# 141 · Learn from alternatives, deaths and successful recoveries

[140 results](../../results/140-hangar/report.md) · [Practice](practice141.py) · [Memory](experience.py) · [Study](study141.py)

Five of six 140 games first changed the demonstrated controls around decisions 269–271. A door can clear at different times as enemies move. The learner must choose from current observations. The code has no location, enemy labels, map data, demonstration timestamps in the live policy or hard-coded doorway index.

## Three changes

1. **Try alternatives under matched conditions.** On a practice seed, run the human controls and find the first three consecutive views with error at least nine against the corresponding demonstration views. Look back four decisions from that divergence and up to eight more to find movement or shooting. Replay on the same seed, changing a short block of controls. Compare the complete clock, RGB and PCM history up to and including the pre-action frame. Reject mismatches. Keep everything after the changed block on the original controls. The measured effect applies to this continuation.
2. **Learn warnings from deaths.** After each autonomous practice game, count observed deaths within the next 24 decisions by actual controls, recent increase in red, sound level and motion. Censor unknown tails. During search or a flash, prefer a supported alternative with lower estimated risk. Preserve door use and committed recovery. A red change can come from the scenery. This estimate measures association.
3. **Carry forward experience.** Store both signs of paired contrasts, update warning counts from completed games and retain off-route examples from successful autonomous games. Keep up to 2,048 recent successful examples. Reload a local checkpoint after each practice game. Keep the original human route and 140 tree intact. No held-out episode, calibration or forced turn enters training.

## Arithmetic and scope

The [140 route](HANGAR140.md) uses a 16 by 8 grid of brightness and texture. The intervention context includes 128 brightness measurements, ten motion trits and five audio trits scaled by 12. Compare identical reference indices, weighting similar pre-action contexts by 16 divided by one plus mean absolute distance, with integer division. Ignore distances above 12. Shrink the weighted mean toward zero with eight extra units of weight. Require at least four points of estimated improvement and a recent difference from the demonstration. A block ends early on a miss or an unexpected route index. A local visual match during a correction may advance the route by up to eight extra positions if it improves error by at least four.

Score the terminal contrast with 256 points for a clean exit, −96 for a death and zero for reaching the end of the controls. Exclude ambiguous endings and timeouts. Add four times the mean reduction in view error over at most 96 jointly observed steps, clipped to ±80. No image score can outweigh a death or a real exit. These scores guide practice. Count only engine-confirmed exits in play.

The risk score is 256 times the death count divided by the support count plus eight. Both options need five observations. Require two deaths, risk at least 20 and a reduction of at least 12. These are supplied thresholds. The graph still represents transitions between views. It has no world coordinates, heading estimate or independently learned geometric map.

All learner calculations are integer. Pixels are widened before subtraction. Differences fit signed 16 bits, local sums use 32 or 64 bits, and the absolute context distance is at most 143 times 255. Timing, hashing, simulator dynamics and reporting are separate. The 140 tree retains its unmerged settings. This is a local comparison of action effects and a test of learning from experience, not a proof of contextual equivalence across all future controls.

## Protocol

Use only the owner's existing 551-decision skill 1 exit and the same local IWAD. The original demonstration seed is a separate in-sample calibration for both fixed playback and 141. Seed before engine initialization there, matching the recorder. All scored arms use identical normal reset semantics. All decisions use four single tics except at an earlier terminal.

| Role | Seeds | Budget |
|---|---|---|
| Shared 140 fit | 13901000 for smoke, practice from 13901001, validation 14001000 | 4,096 practice decisions plus the demo |
| Paired alternatives | 14700001–14700016 | Human controls and up to eight short changes per seed, each up to 551 decisions |
| Autonomous practice | 14710001–14710016 | One game of up to 1,800 decisions after each set of comparisons |
| Primary test | 14720001–14720016 | 16 fresh starts |
| Previous failures | 14500001 and 14500002 | Two separate checks |
| Recovery | 14720001 and 14720002 | One initial left or right turn respectively |

On each scored start run frozen 141, frozen 140 and fixed playback for up to 5,250 decisions including any forced action. Playback waits after its controls end. The base training data are shared. Only 141 gets extra practice. This measures the combined procedure at different training budgets. Analyze the three scored groups separately. Keep E1M2 and 14900000–14900019 unused.

Use the [140 local setup](HANGAR140.md#local-use) with the same environment variables. In a clean checkout of the reviewed code run

~~~sh
timeout --kill-after=20s 1500s bash binary/doom/pilot141.sh "$(git rev-parse HEAD)"
~~~

Keep all local inputs, private recordings, traces and checkpoints under the owner's control. To see a fresh unscored game later, use a new output directory.

~~~sh
"$HANGAR_PYTHON" -m binary.doom play --model runs/141-hangar/model.json \
    --visible --commentary --seed 14730001 --out runs/watch-141
~~~
