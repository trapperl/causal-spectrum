# 143 · When should the map change the player's move?

[142](../../results/142-hangar/report.md) finished 0 of 16 fresh games. The same human buttons finished 5. Every fresh attempt by 142 substituted the same pause, and no planned waypoint took control. This test asks whether the player can finish Hangar, whether it preserves the exits already available through playback, and whether acting on observations gains any more.

## Four changes

1. **Group observations into places.** [Regions](regions.py) groups nearby visits across viewing directions, keeping the first and latest images in each of 16 heading sectors. Travel into a region records the actual control and departure heading on a directed edge. The shape of the sampled path suggests a room or corridor. A local change following USE, with a lower visual threshold when there is an audio response, suggests a doorway. Sparse evidence stays unknown. Room sizes and labels can be wrong. A revisit marks a return to an estimated region.
2. **Keep competing locations.** [Belief](belief.py) scores every position in the demonstration using pixels, stereo, previous buttons and temporal continuity. For each position take the minimum cost over advance, hold, small skip, backtrack and restart, add sensory error, then subtract the best current cost. Display up to four separated alternatives within eight cost units. Confidence needs a margin, three advancing textured matches and no close conflicting action. Scores are relative costs. No map coordinates, automap, game variables or future observations enter the controller.
3. **Let the map steer.** [Wayfinder](wayfinder.py) keeps the recorded controls through short mismatches. Successful paired training plays set a per-position tolerance for the mean error over 24 views, with three units of slack and a floor of 12. After 24 consecutive excessive windows without confident alignment, or at the end of the tape, search for a witnessed return path to a recent anchor. Turn toward a witnessed departure and follow the first edge. With no route, project the next crossing up to ten demonstrated decisions ahead from the last anchor. Bound projection time, break loops and allow the local controller to act. Rejoining requires four advancing matches and has a retry limit. This map is rebuilt each game. Estimates can drift substantially.
4. **Learn when to intervene.** [Guide](guide143.py) fixes a proposed change using only 142 training evidence. On 24 separate practice starts run the human controls and the candidate with identical continuation up to the 551-decision horizon. Require exactly matching pre-change clock, RGB and PCM histories. A cutoff is a failure to exit within the horizon. Exclude ambiguous comparisons. [Gate](gate143.py) uses local sight, motion and sound, keeps the nearest 12 eligible examples plus ties, and counts one outcome pair per start. Let G count wins gained over playback and L wins lost. Require positive support among the closest discordant examples and
   `16 × sum(comb(G+L,k) for k=0..L) <= 2**(G+L)`.
   Four gains and no losses suffice. This one-sided sign-tail rule is a conservative decision heuristic, with no guarantee on new starts. Unfamiliar inputs, interrupted prefixes and exact visual replay keep the original controls at the fork.

## Frozen comparison

Run [study143](study143.py) once, from scratch, with the same verified human E1M1 skill 1 exit. Rebuild [142](HANGAR142.md) including all its practice. Train only 143 on the additional pairs 15010001–15010024. Save and reload both checkpoints. Keep scored games out of training. Repeat the recording seed for calibration only. Leave E1M2 and 14900000–14900019 untouched.

| Group | Starts | Purpose |
| --- | --- | --- |
| Fresh | 15020001–15020024 | Primary comparison |
| Retention | 14820005, 14820006, 14820009, 14820014, 14820015 | Prior playback wins |
| Turned | 14820005 left, 14820006 right | One forced initial turn, counted in the budget |

On each start run 143, 142 and unchanged playback, with four individual tics per decision and a 5,250-decision cap. Playback idles after the recorded sequence. Audit all 93 streams and verify frozen weights. Only a real stock +1 while alive without timeout counts. Report each group separately. A fresh 143 exit meets the gameplay goal. List wins gained, retained and lost against playback. An exit on unchanged controls is evidence for preserving a successful route. To claim a net advantage require more gains than losses on fresh starts. The extra training budget and combined changes limit attribution.

`changed_actions` compares executed controls against time-aligned playback after any forced turn. `map.navigation` counts planning modes, including recovery attempts. `map.changed_by_map` counts waypoint and rejoin selections that differ from the current route command or, after exhaustion, the local forecast. It excludes the learned fork and canned escapes. Neither counter alone establishes a beneficial change.

## Arithmetic and run

Retain [142's integer bounds](HANGAR142.md). Widen pixels to signed 16 bits before differences. The clipped visual sum is at most 3 × 128 × 48 = 18,432 in 32 bits. A sound mismatch adds at most six to twice the visual mean. Bounded restart keeps normalized scores at most 134. A region with scaled covariance C is thin when 9 det(C) ≤ trace(C)² after sufficient spread and samples. Covariance, projection, graph counts and binomial sums use Python integers. Accepted sensory distances are at most 14,592. No floating-point training or control. The simulator, timers and display are external.

Set absolute paths for `HANGAR_PYTHON`, `HANGAR_DEMO` and `DOOM_WAD` in the existing [local environment](README.md). Use a clean pinned worktree with at least 20 GiB free.

~~~sh
timeout --kill-after=20s 1500s bash binary/doom/pilot143.sh "$(git rev-parse HEAD)"
~~~

Keep `runs/143-hangar/model.json` and the individual `tests/*-143.av.html` replays private. The offline viewer shows the current region estimate, alternative count, confidence and steering changes. The illustration in `map.json` selects the first changed-control fresh win, then an unchanged win, then the first fresh failure if necessary. Only derived geometry, counts, categories and flags appear in that illustration.

To watch a separate unscored game later with the checkpoint, use a new output folder.

~~~sh
"$HANGAR_PYTHON" -m binary.doom play --model runs/143-hangar/model.json \
    --visible --commentary --seed 15030001 --out runs/watch-143
~~~
