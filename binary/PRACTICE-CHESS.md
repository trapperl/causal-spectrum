# Rook practice · Can both sides learn from the same game?

[Roadmap](../ROADMAP.md) · [Both players](rook_selfplay.py) · [Saved self-play memory](../results/spectrum/practice/self-player.json) · [Evaluation](../results/spectrum/practice/self-scores.json) · [Browser code](practice_view.html.in)

**[Play a full game in Chess Lab](BOARD.md).** The full player learns from recorded human games and self-play. This page documents the original restricted endgame, whose earlier policies and tests are unchanged.

**[Try the hidden-defender lab](OPPONENTS.md)** to switch among three scripts without telling White. [See what it remembered](../results/spectrum/opponents/report.md) when the original opponent came back.

White has a king and rook. Black has a lone king. White tries to mate in 14 White moves and Black tries to survive. In the default lab **both sides learn from playing one another**. The fixed-defender mode below studies what happens when the opponent changes. These players are specialized for one endgame and learn from outcomes. They share no weights with the separate [transformer comparison](../results/spectrum/duel/report.md).

## Try self-play

From the repository root with Python 3.12, run the following and open the generated file locally. Only the standard library is needed.

~~~sh
python binary/practice_view.py Rook-Practice.html
~~~

1. Choose **Self-play**, then **Practice 32** or **Run 512**. Both sides play real practice games in the browser. Each batch ends with a separate evaluation. The practice starts are different from the 160 test starts.
2. Use **Test White** to play today's attacker against the original defender. Use **Test Black** to see whether the new defender can survive against the original attacker. Switch to **Both learning** to compare their current policies. Changing both players at once can hide real progress on either side.
3. Pick a test position and replay both boards. Save the memory, reload the page and load it again to continue. The fixed-defender and self-play modes keep separate memories.

### How each side learns

White already knows the rules, looks for immediate mate and tries to confine the king while protecting the rook. After a mate it remembers the shortest winning continuation seen from each position it left for Black. Black begins as defender A and always captures an exposed rook. It records how often each position it gave White led to survival or mate. It favors replies that survived more often. During training White tries exploratory moves and Black chooses its best known defense. Both learn after the game ends.

Black adds a correction to its original preference for the center and distance from White's king. For a position with `s` survivals and `m` mates the correction is `floor(28 * (s - m) / (s + m + 1))`. The extra one dampens changes from sparse evidence. White and Black use the same board symmetries but different memories. White explores with probability 18% among eligible non-mating moves. In self-play it adds 120 to the cost of a remembered move per prior visit to the same resulting position that game. This reduces repeated attempts at a continuation that failed. An episode that encounters a reserved evaluation position is discarded. Testing freezes both memories and disables exploration.

A training episode starts with random seed 9739100 plus its cumulative index. The [Python player](rook_selfplay.py) and [browser player](practice_engine.js) use the same seeded draws. A successful defense means surviving the 14-move challenge, including captures, stalemates, repetitions and timeouts. A timeout can still be a winning chess position for White with more time.

### Scores in the lab

All three columns use the same 160 practice-excluded starting positions. Each batch uses the latest attacker and defender. A new episode starts with a fresh position. There are no demonstrations from a human or a stronger chess engine.

| Episodes | White mates vs original Black | Black survives vs original White | White mates vs current Black |
|---:|---:|---:|---:|
| 0 | 88 | 72 | 88 |
| 8 | 116 | 70 | 107 |
| 16 | 114 | 88 | 81 |
| 32 | 126 | 82 | 90 |
| 64 | 142 | 56 | 78 |
| 128 | 145 | 52 | 98 |
| 256 | 148 | 69 | 69 |
| 512 | **151** | **104** | 64 |
| [4,096](../results/spectrum/practice/continued.json) | 140 | 109 | 108 |

**A second check on unseen starts.** The 160 lab starts informed design choices. We then tested all 152 remaining reserved symmetry classes, one position per class in a seeded orientation. White improved from 90 to 143 mates against the original Black after 512 episodes. Black improved from 62 to 97 defenses against the original White. Against each other the trained players produced 59 White mates. After reloading and reaching 4,096 episodes, those three counts were 136, 102 and 100. Extra practice made White worse against its original opponent even as it improved against the current one.

**What went wrong initially.** The [first version](../results/spectrum/practice/pilot.json) let both sides pick exploratory moves. White could replay an apparent winning line even when Black had already stopped it. After 512 episodes White dropped from 88 to 61 mates against the original opponent while Black improved from 72 to 104 defenses. Trying a repetition cost alone brought White back to 101 on these development starts. We kept that change and removed random defensive mistakes from training. The final result comes from one training seed and this narrow task. Neither policy is an optimal chess player.

The saved 512-episode memory contains 519 White positions and 1,769 Black positions in 30,167 bytes of JSON. Of 512 episodes, 49 stopped on a reserved turn. At 4,096 episodes the count was 466. Positions later on evaluation paths can occur in other games. The independent unit for testing is the reserved start, not every move inside it.

### Reproduce or resume

~~~sh
python binary/rook_selfplay.py --games 512 --save pair.json --scores first.json
python binary/rook_selfplay.py --resume pair.json --games 3584 --scores continued.json
python binary/rook_selfplay.py --pilot --games 512 --scores pilot.json
python -m unittest discover -s binary -p 'test_*selfplay*.py'
~~~

The [parity checks](test_selfplay_engine.py) compare the browser and Python at eight checkpoints, including both memories, resumed learning and games with frozen opponents. The pilot flag replays the initial algorithm separately.

## Fixed defenders · Can a learned strategy hurt?

On 160 held-out starts, White went from **88 to 158 mates** after 512 practice episodes against the same defender. It learned some bad habits for a different opponent. Blindly using that memory against the new defender dropped the score from 54 to 25. After another 512 episodes with a separate memory for the new opponent, it reached 159. Every earlier evaluated game against the first opponent replayed exactly as it did before the switch.

This is a separate small continual-learning demo. The chess policy uses no weights from the board planner or its transformer comparison. The fixed-defender mode here assumes a known opponent identity. The [next lab](OPPONENTS.md) removes that assumption. Full chess and learning from videos remain open.

### Try a switch

1. In **Fixed defenders**, select **Defender A**. Choose **Practice 32** for one batch or **Run 512** to practice 512 additional episodes, scored after each batch of 32.
2. Select **Find a new win** to replay a position White learned to solve. Choose any of the 160 test positions to compare the starting and current policies side by side.
3. Watch the orange bar to see how well A's memory does against B. Switch to **Defender B** and practice. Check the score against A again.
4. **Save memory** exports both learned tables and episode counts. Use **Load memory** to continue from that file. Reset or reload to clear the in-browser memories. **Saved run** shows the recorded checkpoints independently of your training.

The live player starts from empty memories and plays the games locally. It uses the same seeded draws as Python. The [engine tests](test_practice_engine.py) train without any recorded moves or scores, compare both final memories and verify all evaluation replays at the saved endpoint. Use Node to run the JavaScript checks alongside the Python tests.

~~~sh
python -m unittest discover -s binary -p 'test_practice*.py'
~~~

To train directly in Python and continue from a saved memory, use the following.

~~~sh
python binary/practice_chess.py --games 512 --save my-rook.json --replay my-games.json
python binary/practice_chess.py --resume my-rook.json --games 128 --save my-rook-640.json
~~~

The episode count is **per opponent**. The browser supports independent counts. Python's paired run requires equal starting counts for the two opponents. To continue directly from the two supplied memories, run the following.

~~~sh
python binary/practice_chess.py --resume results/spectrum/practice/player.json --games 128 --save continued.json
~~~

### What changes as it plays

White knows the chess rules, recognizes immediate mate and tries to keep the rook safe. Its initial strategy brings its king closer and limits Black's escape toward the center. During practice it occasionally explores a different safe move. It receives no expert games, engine evaluations or optimal endgame table.

After a checkmate, White stores the **fewest remaining White moves it has seen** from each position it left Black in. Rotations and reflections share a record. At a later turn it checks for mate first, then prefers a known short continuation over its initial strategy. A new start can lead into a familiar winning line. The remembered cost describes a successful game against a particular policy. It offers no guarantee against a stronger defender.

Black captures an unprotected rook whenever possible. Otherwise both defenders prefer squares closer to the center. A breaks ties by moving away from White's king. B breaks ties by approaching the rook. Both resolve residual ties deterministically. White can inspect legal replies but the game chooses the actual defender's move.

### The full learning curve

Each evaluation repeats **all 160 starts** with exploration disabled and memory frozen. The zero-episode row is the unchanged strategy. Practice against A runs to completion first. Then a second memory starts empty and practices against B. The last column checks A again after each stage of that second phase.

| Episodes per defender | A with A memory | B using A memory | B with B memory | A after practice on B |
|---:|---:|---:|---:|---:|
| 0 | 88 | 54 | 54 | 158 |
| 8 | 107 | 44 | 82 | 158 |
| 16 | 107 | 46 | 103 | 158 |
| 32 | 112 | 50 | 115 | 158 |
| 64 | 138 | 51 | 122 | 158 |
| 128 | 153 | 36 | 151 | 158 |
| 256 | 157 | 30 | 155 | 158 |
| 512 | 158 | 25 | 159 | 158 |

At the end, A gained 71 wins and lost one relative to its starting policy. Even within a single opponent, practice can hurt an earlier skill. The two memories contain 751 and 656 positions. The combined JSON checkpoint occupies 14,500 bytes, excluding Python, rules and working memory. Keeping the memories separate protects the first opponent's strategy by construction. The additional memory cost and supplied routing matter.

The saved replay shows the first evaluation start newly solved by the final policy. Initially the rook drifts along the first rank until time runs out. With 64 practice episodes White mates in 14 moves. With 512 it mates in seven.

## How to interpret the score

- Every initial position has White to move, nonadjacent kings, no castling rights and no check on Black. A rook capture leaves a drawn king-versus-king position. Stalemate and threefold repetition stop the game. Running out of the 14 moves counts as a miss even if the position remains winnable.
- A fixed symmetry-based split reserves White-to-move positions whose canonical key is divisible by 71. The 160 evaluation starts use distinct reserved keys sampled with seed 927071. Practice starts elsewhere. A practice episode stops without updating if it reaches a reserved White turn. This happened 36 times for A and 28 for B, counted within the 512 episodes each. Later positions and Black-to-move continuations can overlap by design.
- Training uses separate random streams based on the opponent and cumulative episode count. Reloading the checkpoint resumes those streams. Held-out games never update either memory. The scores describe one deterministic run with selected heuristics and a move limit informed by earlier pilots. They do not measure strength against a chess engine or human opponents.
