# 142 · Building a mental map of Hangar

[141 results](../../results/141-hangar/report.md) · [Study](study142.py) · [Spatial memory](spatial.py) · [Player](mapped.py) · [Viewer](map_viewer.py)

Can an integer player build its own map while playing, recognize a circuit and use successful paths to finish Hangar on fresh starts? In 141, the player once spent about 4,890 decisions in a small region while its immediate predictions kept looking right. Ten winning changes and two successful fixed replays supplied no complete routes to the next game.

## What the player knows

- **Position and heading.** [Dead reckoning](odometry.py) starts at an arbitrary origin. Executed controls predict motion. A visual comparison estimates whether the scene actually moved, suppresses global brightness changes and refines turn angle when shifted rays agree. A full turn is 256 units. A sustained forward step is about 16 local units. Heading and distance scales are supplied approximations. Sliding, moving enemies and flat textures can cause drift.
- **Recognizing places.** Each episode builds a directed graph of oriented landmarks. Similarity in position, heading and visual features proposes a revisit. To correct accumulated drift, require a nonuniform picture, an older landmark and matching prior and current views. A correction is a hypothesis. The program cannot inspect the map, engine coordinates, object labels, inventory or health.
- **Context matters.** [Contextual equivalence](../../docs/context.md) motivates testing whether different arrivals have the same consequences under the same action. Split a landmark if each of two histories repeatedly yields a distinct image or sound response. Redirect the affected links. This is a conservative empirical split, with no claim of exact equivalence under every future sequence.
- **Complete experience.** The [archive](atlas.py) retains descriptors, sound summaries, estimated poses and buttons for every verified training win, including unchanged and altered replays. The human example remains separate. Competing alternatives within two positions share evidence, with additional weight on exact timing. Keep negative outcomes and require wins on two different practice seeds. Compare offers before committing to one. Recent views, sound, controls and pose rank successful paths. Ordinary play can switch paths after a supported branch or rejoin a remembered route during search.
- **Two speeds.** The fast controller checks the current view and action on every decision. The slow planner normally searches every eight decisions, also after corrections and during recovery. It searches up to 24 witnessed links and roughly 256 nodes for a reachable waypoint. A repeated sequence of 3–48 places or route indices, or a restricted 96-decision history, can trigger an escape. Prefer a witnessed way out of the circuit. Otherwise commit to a supplied short recovery. Check the final approach before relying on an exit prediction.

The graph resets between scored episodes. Practice trajectories and learned warning counts persist in a frozen checkpoint. The map visualizes the player's own estimates, including mistakes. A landmark is a view with an orientation, so several can occupy one room.

## Comparison

Use the same one successful human recording, stock E1M1 skill 1 and the [141 practice procedure](HANGAR141.md). Observe those games to collect wins while independently preserving the 141 control. Then give 142 eight autonomous practice games on 14810001–14810008, at most 1,800 decisions each. Freeze both models. Calibration plays the recording seed separately using the recorder's seed order. Never count calibration or practice as test wins.

| Test | Starts | Players |
|---|---|---|
| Primary | 14820001–14820016 | 142, 141, recorded controls and a fixed practice winner when distinct |
| Known loops | 14720007 and 14500001 | 142, 141, recorded controls |
| Turned starts | 14820001 left and 14820002 right | 142, 141, recorded controls |

Choose the first successful tape for the highest scoring supported offer using practice only. Fixed policies wait when the tape ends. Limit every test to 5,250 decisions, including forced actions. The primary metric is clean exits with the stock +1, alive and without timeout. Compare changes from both fixed sequences and count planner use, inferred revisits, contextual splits and escape attempts. No measured result here establishes accuracy against a surveyed map. The combined procedure has eight extra practice games and cannot isolate a single change. Keep E1M2 and seeds 14900000–14900019 unused.

## Arithmetic and local replay

Perception, memory, fitting and planning use integers. The two-pixel brightness numerator is at most 2,040. Subtracting a common brightness offset leaves at most 510 in absolute value. Widened 32-bit sums suffice for 2,880 samples, the ray scores and 4-frame coarse retrieval. Pose integration, route scores and graph counts use Python integers. Even 5,250 diagonal steps at 32 + 26 units each fit signed 32-bit stored positions. Simulator clocks and browser rendering are outside the policy.

Use the local 141 environment with `HANGAR_PYTHON`, `HANGAR_DEMO` and `DOOM_WAD` set to absolute paths. Launch once at the reviewed code revision.

~~~sh
timeout --kill-after=20s 1500s bash binary/doom/pilot142.sh "$(git rev-parse HEAD)"
~~~

Open a private `runs/142-hangar/tests/*-142.av.html` file offline. Press Replay to see landmarks appear, pause, or drag the slider. Seeking back hides future places. The first fresh exit, or first fresh attempt if none exits, supplies a compact map illustration containing only estimated geometry, IDs and display labels. It excludes buttons, photos, audio, game assets and human calibration data.

To watch an additional unscored game later, use a new output directory. Its map replay is saved beside the local recording.

~~~sh
"$HANGAR_PYTHON" -m binary.doom play --model runs/142-hangar/model.json \
    --visible --commentary --seed 14830001 --out runs/watch-142
~~~
