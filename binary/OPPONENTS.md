# Can White spot a different opponent?

[Roadmap](../ROADMAP.md#the-next-build-in-order) · [Results and failures](../results/spectrum/opponents/report.md) · [Player](opponent_model.py) · [Environment](opponent_game.py) · [Earlier self-play](PRACTICE-CHESS.md)

White has a king, a rook and 14 moves to mate. Give Black a different style without telling White. See when White stops trusting its usual moves, trains a new strategy and recognizes the first defender again.

## Try it offline

From the repository root, run the following with Python 3.10 or newer and open the resulting file. The lab works offline on a CPU.

```sh
python binary/opponent_view.py Opponent-Lab.html
```

1. Select **B** and **Play 32**. Choose **Replay first switch** and step through Black's replies. On the fourth game, Black plays h4 with h2 available. For choices with these same relative features, White saw the opposite preference 1,080 times and this one zero times. Those counts pool similar choices across boards.
2. Select **C** and **Play 32**. White now has three memories. Its score against A has fallen from 158 to 133 out of 160. The test starts each game with the currently active strategy.
3. Use **Save memory**. Restart and **Load memory** to resume. Select **A** and **Play 32**. It takes three games to commit to the first memory again. The earlier 158 wins all return. Check the **Lost** column to catch regressions even if the total rises.
4. Use **Play one** to try short changes or **Auto** to keep playing. **Retest** runs all three defenders on the same reserved positions without changing memory. The first switch counter records the first lasting change, which can be wrong. It counts discarded attempts too.

These steps assume a fresh lab and its built-in seed. To start with all three memories from the first scored stream, use the checkpoint below. The Start column then measures that checkpoint. Saved files contain the learned tables, selection, pending evidence and episode counter. Replay history and the environment's next defender are local to a session.

```sh
python binary/opponent_view.py Trained-Lab.html --source results/spectrum/opponents/trained.json
```

## What White learns

Black always captures an exposed rook and otherwise prefers the center. A breaks ties by avoiding White's king, B by approaching the rook and C by avoiding the rook. Each script uses a canonical board index to settle any remaining tie. White knows the rules and can enumerate legal replies. It receives neither the script nor a signal when it changes. A profile describes behavior, so two players who make the same choices are indistinguishable.

**Compare choices.** For the played square and each available alternative, compare depth from the edge, distance to White's king, distance to its rook and the canonical index. Encode less, equal and greater as 0, 1 and 2. The four base-three digits give an index from 0 to 80. Reversing the choice sends index `i` to `80-i`. Skip complete ties, forced replies and captures. Count a comparison type at most once per reply. Within a game, the same board and reply cannot vote twice.

**Test for conflict.** In each profile let `N[i]` count past choices with those four signs. A reply conflicts if at least one of its comparisons satisfies

$$
N[80-i]+1 \ge 4\,(N[i]+1).
$$

Adding one on each side keeps a single observation from making the opposite choice implausible. Three against zero is just enough. This integer ratio is a rule for ranking evidence. It gives no calibrated probability of a new opponent. Each reply adds at most one conflict per profile.

**Act now, update later.** White starts each game using the active profile. The first contradiction makes it fall back on the existing chess heuristic. If just one memory has no conflicts and every other memory has at least two, White can try that memory within the game. If all conflict twice, White continues with the heuristic. No provisional choice writes to the tables.

**Accumulate evidence across games.** Each memory has a doubt score between 0 and 9. After an informative game, add −2 for no conflicts, +1 for one and +3 for at least two. Clip the result to the interval. This bounded cumulative sum is a simple change detector. It discounts isolated surprises while keeping repeated disagreements. A game without a comparison cannot clear pending doubt. Reaching a reserved position discards that attempt.

- At zero doubt about the current memory, keep it.
- If a single other memory has zero doubt and all others reach 9, recall it.
- If every memory reaches 9 and a slot is free, open a new one.
- Otherwise keep the current selection for the next game and withhold training credit. At the eight-slot limit White can still recall an existing strategy. It never evicts one automatically.

Confirmation clears all scores. Only the confirmed memory receives the current game's comparisons. Only a mate writes a cost, the shortest remaining path to mate observed after each White move. The original profile replays the [earlier training](PRACTICE-CHESS.md#fixed-defenders--can-a-learned-strategy-hurt) and is sealed after 512 attempts, including 36 discarded games. Later profiles stop updating after 512 credited games. Sealing protects the original skill. Recognizing when to use it is the learned part.

The features are hand-selected to cover these three scripts. The model learns the signs they prefer and the winning continuations. It cannot infer identity from identical behavior or recognize every strategy. The [noisy test](../results/spectrum/opponents/report.md#when-black-plays-inconsistently) shows a concrete failure. This specialized endgame player is separate from the 32-step planner and the two-sided self-play demo.

## Arithmetic

One profile stores 81 comparison counts, each bounded by 512 × 14 = 7,168. The largest scaled count is 28,676. Cost keys are below 262,144 and costs are 0 through 13. The game counter stops at four billion so the built-in practice seed stays within the browser's 32-bit seed path. Recognition and the chess scores use integers. The inherited 18% exploration draw, browser display and summary statistics use floating point. The checkpoint sizes in the report measure serialized state, excluding the interpreter, temporary boards and caches.
