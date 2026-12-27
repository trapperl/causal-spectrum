# 154 · Chess by contextual equivalence and self-play

**Which math is in the player?** The owner's [finite contextual equivalence rule](../docs/context.md) determines which observations may contribute to each learned value. Repeated refinement by the destination's role tests delayed distinctions. Self-play chooses how many of those distinctions to use. Removing sharing changes actual decisions. Strength against Stockfish is a separate measurement.

[Player](chess_repair.cpp) · [Tests](test_chess_repair.cpp) · [Training and matches](chess_repair_run.py) · [Referee](chess_repair_match.js) · [Replay audit](chess_repair_audit.js) · [Design review](../desk/154.md)

The [old Stockfish score](../results/play-and-tell/report.md) belongs to the integer mutation player. This replacement keeps its chess rules, search and confirmation test. It starts from zero, with none of the 30 learned values, the old feature evaluator, mutation, Stockfish feedback, human games or language model. The earlier [human move comparison](CHESS-SPECTRUM.md) is also separate.

## Matched results

**[Stockfish 19 report](../results/154-chess-repair/report.md)** · [Totals](../results/154-chess-repair/summary.json) · [Changed decisions](../results/154-chess-repair/impact.json) · [All games](../results/154-chess-repair/games.json.gz)

The selected model used 622,592 fitting games through round 304. It scored 310 wins, 15 draws and 315 losses across the five rated settings, 49.6%. The concurrent original scored 58.7%, the separate-address control 12.0% and shuffled 5.9%. At the 1320 setting the repair earned 105½ points to the original replay's 101½. It trailed at each higher setting. These are scores against Stockfish, with no direct match between the two players.

The 97 classes in the short development run did **not** persist. Seed 22 chose levels 6, 2, 1, 1, 1 and 4. These leave exactly the 184 mirror pairs. The first decision changed on 155 of 256 comparisons against separate addresses, 194 against shuffled, 191 against coarse-only and zero against mirror-only. This supports pooling under these conditions. It cannot separate the strength gained from ordinary piece values and the contribution of reflection. It provides no evidence that broader positional sharing improves play.

Run `node binary/verify_chess_repair.js` at the repository root to replay the public archive without private values or Stockfish. This [independent check](verify_chess_repair.js) uses the same published chess referee. It verifies opening IDs, both colors, every move, endings, scores, the 320 paired comparisons per control and published changed-move examples. The private models are required to regenerate the decisions themselves.

## What can share a prediction?

A piece on a square is an address. View Black from its own end by reflecting ranks. There are 368 addresses, including 48 for pawns. Test a token with a clear path and either a vacant destination or an enemy there. Enumerate each possible destination and promotion using the supplied movement rules. This relation deliberately excludes check, intervening blockers, castling and en passant. The real game and search still enforce all four.

1. Group addresses having identical **sets** of capture shapes. The supplied questions distinguish horizontal, vertical, diagonal and unequal-axis moves and whether they extend beyond one step. This recovers the six familiar piece kinds. It does not discover chess from images.
2. For each previous group, compare the **joint** outcomes of absolute file displacement, signed rank displacement and the resulting token's previous group. Do this separately for quiet movement and contact. Count each available move once. Divide each nonempty count row by the greatest common divisor of its entries. Two addresses share a group only if both complete normalized rows and their previous group agree. The full graph is retained while fitting the partition.
3. Repeat until stable. A move can distinguish two addresses because of where it leads, even if today's immediate observations match. Every split retains a separating probe and its two counts. The successive class counts are 6, 115, 150, 167, 175, 178 and 184. At the last level only horizontal mirror pairs remain. For instance, a pawn on a3 and a pawn on d3 share their first refined row. Later destination classes distinguish them.

This is exact for the listed movement questions. It does **not** certify that the addresses have the same value on real boards. Ignoring some later distinctions is a prediction to test. The closure here is a classical construction inspired by the project's work on [delayed readouts](../desk/math-astra.md).

## What self-play teaches it

Start with no evidence. In each fitting game sample one before-move position from the first 64 decisions after the random opening, using a separate reservoir sampler. Only the final real game result supplies a label. Store integer wins, draws and losses separately at each original address. Count from the side owning the token. Opposing tokens at identical oriented addresses cancel.

| Question | Evidence and pooling |
|---|---|
| What is one extra unit of this role worth? | Require one surplus unit in exactly one coarse family and equal inventories everywhere else. Take one eligible unmatched address on the richer side. Pool its result by coarse family. |
| Where is a unit useful? | Within each family having equal inventories on the two sides, record the result for each unmatched location. Try every refinement level. Counts at different addresses in a game are correlated. |

**Choosing a level.** For each family and level, a previous group's wins minus losses predict a direction. On the next batch score +1 for each correct direction and −1 for each wrong one. A draw or no prediction contributes zero. Only after grading does the batch enter the table. Select the level with the highest cumulative score for that family, preferring less detail on ties. Keep individual evidence even when the chosen level changes.

**Yes, this still counts outcomes.** Each term is a signed contrast of wins and losses, with integer division toward zero. For counts W, D, L let n = W + D + L. One address contributes the sum of two estimates drawn from their respective pooled cells.

- Surplus contributes `8192 × (W − L) / (n + 32)`.
- Location contributes `2048 × (W − L) / (n + 64)`.

These scales and denominators are supplied. They bound the estimates and damp small samples. Missing evidence contributes zero. The board evaluation sums White minus Black and changes sign for Black to move. Even 32 tokens give magnitude below 327,680, below the mate score of 1,000,000. Counts and products use signed 64-bit integers. The loader rejects negative counts or counts above a billion per outcome per address. The C++ training, tables, prediction, comparison, search and move selection use integer operations throughout. No floating-point model, gradient updates or backpropagation. Python orchestrates jobs. The external JavaScript referee uses Number for integer move codes and counters. Stockfish is an independent opponent. Neither is part of the learner.

**Selection.** Each round collects 2,048 games of the current player against itself, two tie streams on each random opening of 6–10 plies. Rebuild the candidate from cumulative observations. It plays the incumbent for 800 new games and each plays an archived player for 400 games, switching colors on identical openings. Require positive net wins, squared net wins greater than twice the decisive games and an archive result no worse than 20 net wins below the incumbent. Only fitting games update evidence. Training draws include a 240-ply cutoff after the opening. Stockfish games have no such cutoff. The [historical search](../results/play-and-tell/training/chess_practice_original.cpp) looks ahead two plies in training and four in the match, then follows captures. Its horizon and repetition approximations remain.

## Controls and limits

The reported player is always seed 22 from the two simultaneous 900-second runs, 13 threads per run, seeds 21 and 22. Finish the round already started. This matches the old time budget, not the number of games. No reselection. All three new readouts use the same accepted training observations. The repaired player generated them and the coarse family questions determined eligibility even for the controls. Keep its capture ordering fixed. This compares pooling at evaluation time. It does not compare three independently trained policies.

| Player | Difference |
|---|---|
| Repaired | Learned level per family and pooling by the selected equivalence classes |
| Single | Use each address's own two count rows |
| Shuffle | Permute the assignments jointly with seed 15400001, preserving both lists of class sizes |
| Original | Archived seed-22 player with its own old search executable and 30 private numbers |

Each player faces the five rated settings of Stockfish 19 for 640 games. Run the four players concurrently under the same cap. Only the repair also plays the three skill settings. Keep the [original openings and settings](../results/play-and-tell/chess.json), both colors, one thread per player, 16 MiB hash and 50 ms for each Stockfish move. Reusing openings, wall-clock timing and weak-engine randomness preclude a bit-identical replay. Compare paired opening scores and report the original 748 doubled points separately. The historical 107-win replay was another session.

The audit recomputes the outcome and legality of all 2,944 games. It replays the first decision for both colors on each of 128 openings at the first applicable rating (1320 or 1400). It also checks coarse-only and full mirror-only sharing on those 256 decisions. Reply prediction totals are checked as sums. Changed decisions, a higher score than both controls, and beating the concurrent old player are separate findings. This is a chess component, with no demonstrated cross-domain transfer.

## Local verification

From the repository root, choose fresh output folders. No Stockfish or archived model is needed here.

~~~sh
mkdir -p runs/154-check
g++ -std=c++17 -O2 -pthread binary/test_chess_repair.cpp -o runs/154-check/tests
runs/154-check/tests runs/154-check
g++ -std=c++17 -O3 -march=native -pthread binary/chess_repair.cpp -o runs/154-check/player
runs/154-check/player roles
node binary/test_chess_repair_match.js
node binary/test_chess_repair_audit.js
python3 -B binary/test_chess_repair_run.py
~~~

The Node and Python tests use mock processes. A separate development check with seed 19001, eight threads, three full rounds and depth two ran 10,944 games of which 6,144 supplied observations. It selected depths 2, 1, 1, 0, 1, 2 in pawn, knight, bishop, rook, queen, king order. It used 97 positional classes, 87 fewer than reflection alone. At depth four, after each of the 20 legal first moves, the reply changed 18 times against single, 14 against shuffle, 15 against coarse and 10 against mirror. All predicted lines were legal. These are development observations only. No Stockfish result is included in those numbers.
