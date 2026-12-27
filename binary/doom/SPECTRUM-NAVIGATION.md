# Free navigation from local Hangar recordings

**This is a new sensor-driven alternative for the earlier Doom studies.**
It uses the project's empirical contextual equivalence rule to share
measured action effects. It has not been run on the owner's recording or
in a native Doom game here. No exits or gains are claimed.

The [controller](spectrum_navigate.py) chooses every action from current
RGB and completed stereo, the prior observation, its own previous button set
and recent prediction errors. There is no champion plan, demo cursor,
elapsed time, map position or game identifier in the player. The separate
[single-decision experiment](SPECTRUM-REPAIR.md) still uses the old champion.

## Run locally

From the repository root, use Python 3.11+, NumPy, OpenAL Soft and
ViZDoom 1.3.3. Set DOOM_WAD to the owner's matching original IWAD and
HANGAR_DEMO to a selected .stream file with its .outcome companion,
the companion itself, or an existing .av.gz recording. Use a clean exit
if available. Multiple selected files may follow --demo. Additional
recordings of failures can provide evidence about traps.

~~~sh
python -B -m unittest -v binary.doom.spectrum_nav_tests
python -B -m binary.doom.spectrum_navigate --iwad "$DOOM_WAD" --demo "$HANGAR_DEMO" \
  --skill 1 --fit-only --out "$HOME/hangar-nav-fit"
python -B -m binary.doom.spectrum_navigate --iwad "$DOOM_WAD" --demo "$HANGAR_DEMO" \
  --skill 1 --games 4 --cap 5250 --out "$HOME/hangar-nav-play"
~~~

The unit checks cover the packet format and decision contracts only.
The second command trains in memory and writes diagnostics. The third
refits and runs three controllers on each of the same four starts, for
12 games in total. Each game ends after at most 5,250 choices. Use fresh
local output directories. Keep all inputs, traces and paths private.
The runner rejects overlapping test seeds, duplicate sensor recordings,
wrong IWADs and explicit skill mismatches. Older files without a skill label
are counted in the report. Confirm their difficulty independently.

## Where the mathematics enters

1. Each pre-action sample supplies patch brightness and stereo features.
   A supplied, lossy view key records brightness band, audio strength and
   balance, plus four left/right comparisons. A history consists of that
   key, the preceding key and the preceding action. Detailed sensor samples
   are deduplicated and sorted for localization, removing recording order.
2. For each distinct menu of **observed** button sets, build an
   [EffectTable](../effect_rows.py). Each row counts the joint outcome
   of a button set, consisting of terminal status, next view and visible
   change. Two histories may substitute only when the menus match and
   every row is identical after removing common multiplicities. A missing
   action never counts as a match. The report separates histories with
   only one known action and merges with multiple actions. Check the
   observed past witnesses for cases in which a common action produces
   different distributions despite identical present cues.
3. Connect observed successor histories into a directed graph. A reverse
   search measures the shortest observed path to an exit. This distance
   is optimistic because paths can cross aliased states. The policy
   predicts an integer continuation score from each action row, giving
   credit for exit proximity and visible change and penalizing death.
   The grouped controller averages continuation values over equal
   one-step histories. The separate control keeps the exact same graph
   and values local. Equal one-step rows do **not** prove equal futures.
   A unit check deliberately covers a harmful transfer.
4. Match the last two detailed audiovisual samples against observed
   templates. Subtract penalties for sensor distance, a conflicting prior
   control, stalled views and predictions contradicted by the next view.
   Recent repeated failures or visits veto that button in that view.
   If no nearby supported alternative remains, stop and record abstention.
   No action sequence is played on a miss.

The controller, learning and comparisons use integers. The game engine
and legacy file conversion are external. These are associations from play,
so unseen interventions remain unknown. The sensor encoding, proximity
limits, goal scores, trap thresholds and graph search are supplied.
No backpropagation is used.

## Read the results

Inspect summary.json for the number of reachable histories, observed
merges and past witnesses. Compare grouped, separate and current-only
exit counts by seed. The current-only arm removes the previous sample
and previous control from localization and the graph while retaining
the trap safeguard. All arms reset episode memory at the start.
Each trial reports endings, unknown histories, surprises and vetoes.
The grouped trial's changes field counts actual choices that differed
from the unshared ranking **at that same observation**. Check this
before crediting any exit to sharing. The local traces include each
prediction and its support class size. With a single run there may
be little action coverage, no effective transfer, or early abstentions.
