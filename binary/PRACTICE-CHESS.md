# Rook practice · Getting better by playing

[Roadmap](../ROADMAP.md) · [Player and experiment](practice_chess.py) · [Saved memories](../results/spectrum/practice/player.json) · [Scores and replay](../results/spectrum/practice/replay.json)

White starts with a king and a rook. Black has only a king. Can White learn to checkmate within **14 White moves**, then keep the skill when the opponent changes?

On 160 held-out starts, White went from **88 to 158 mates** after 512 practice episodes against the same defender. It learned some bad habits for a different opponent. Blindly using that memory against the new defender dropped the score from 54 to 25. After another 512 episodes with a separate memory for the new opponent, it reached 159. Every earlier evaluated game against the first opponent replayed exactly as it did before the switch.

This is a separate small continual-learning demo. The chess policy uses no weights from the board planner or its transformer comparison. It assumes a known opponent identity and a specific endgame. Full chess, learning from videos and automatically recognizing a new opponent remain open.

## Try it

From the repository root, use Python 3.12. Only the standard library is needed. The first command builds an offline practice lab with a [live player](practice_engine.js) and a separate replay of the saved games. Open the resulting HTML file in a browser.

~~~sh
python binary/practice_view.py Practice-Replay.html
~~~

1. In **Live practice**, select **Defender A**. Choose **Practice 32** for one batch or **Run 512** to practice 512 additional episodes, scored after each batch of 32.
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

## What changes as it plays

White knows the chess rules, recognizes immediate mate and tries to keep the rook safe. Its initial strategy brings its king closer and limits Black's escape toward the center. During practice it occasionally explores a different safe move. It receives no expert games, engine evaluations or optimal endgame table.

After a checkmate, White stores the **fewest remaining White moves it has seen** from each position it left Black in. Rotations and reflections share a record. At a later turn it checks for mate first, then prefers a known short continuation over its initial strategy. A new start can lead into a familiar winning line. The remembered cost describes a successful game against a particular policy. It offers no guarantee against a stronger defender.

Black captures an unprotected rook whenever possible. Otherwise both defenders prefer squares closer to the center. A breaks ties by moving away from White's king. B breaks ties by approaching the rook. Both resolve residual ties deterministically. White can inspect legal replies but the game chooses the actual defender's move.

## The full learning curve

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
