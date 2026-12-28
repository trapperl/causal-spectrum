# 156 · Which future choices survive contextual grouping?

**The owner's rule did the work in the planning half, and it passed with no errors. The prediction half did not pass.** Rook roles helped predict queen endings, and beat every control that uses the same agreement rule by more than 5 points. They lost to a plain majority count, which the pass rule also required them to beat.

| Question | Verdict |
|---|---|
| Can a player choose every best move from the roles alone? | **Pass.** 0 errors on 399,113 boards |
| Do rook roles predict queen options well enough? | **Not passed.** Beat 4 of 5 controls, lost to flat majority |

## Planning: a rebuild, passed

**The rule started with 6 groups: whose turn it is, and live, check, mate or draw.** It then split boards only when one could reach a role the other could not. It was told nothing about squares, pieces or symmetry.

| Refinement | Roles | Boards with the wrong set of best moves | Wrong win or draw | Wrong mate distance |
|---|---|---|---|---|
| R2 | 47 | 384,416 | 372,516 | 373,444 |
| R4 | 1,653 | 382,420 | 351,004 | 356,968 |
| R6 | 24,589 | 246,572 | **0** | 198,356 |
| R8 | 44,718 | 46,044 | 0 | 15,248 |
| **Final, R12** | **49,888** | **0** | **0** | **0** |
| Final roles scrambled | 49,888 | **396,571** | 367,304 | 376,109 |

- **Each further look mattered.** By R6 every win or draw was right. Finding every best move took the full refinement.
- **The scramble changed nearly everything.** It has the same number of roles with the same sizes, but got 99% of boards wrong. Which boards belong together is what counts.
- **Most of the reduction is symmetry.** Rotations and reflections alone give 50,016 groups, and the final roles number 128 fewer. No symmetry group was split. The rule found this symmetry without being told.
- **Beyond symmetry:** 46 roles join several symmetry groups. Two hold finished positions. The other 44 are playable, and 21 of those offer a real choice between different futures. In the example reported by the program, two boards that are not mirror images both give Black two moves. The moves lead to the same two futures, and one is better.
- **It does not save storage.** With the lookup from boards and moves included, the role version takes 41.8 MB and the plain one 40.5 MB.

Zero errors is expected if the code is right, so this confirms the build. It is not evidence of stronger general chess.

## Prediction: from rook to queen, not passed

The model learned only from rook endings. It saw two plies of each queen board and predicted which roles the next ply could reach. Each question is scored from −100 to +100, and a guess that ignores the board gets exactly 0. One board per symmetry group:

| Arm | White to move | Black to move | **Average** | R2 lead |
|---|---|---|---|---|
| **R2 agreement**, the owner's rule | 12.3 | 16.2 | **14.3** | |
| R1 agreement, one ply | −4.5 | 15.9 | 5.7 | +8.5 |
| Flat agreement, replies merged | −0.2 | 16.4 | 8.1 | +6.2 |
| Shuffled R2 agreement | 3.5 | 13.5 | 8.5 | +5.8 |
| **Flat majority**, ordinary counting | 8.0 | 31.3 | **19.6** | **−5.4** |
| Question only | 0 | 0 | 0 | +14.3 |
| *R2 majority, diagnostic* | *10.9* | *31.0* | *20.9* | |

- **The shuffle lowered the score from 14.3 to 8.5.** Matching the right two-ply view to the right future carries real information here.
- **The two turns differ.** With White to move, R2 beat all five controls by at least 4 points. With Black to move it was level with R1 and flat, and far behind majority.
- **Why majority wins:** agreement answers only when every training example agrees, and otherwise says unknown. On Black's questions it left 45,683 of 61,272 unanswered. Majority guessed nearly all of them.
- **Using R2 with majority voting scored highest of all, 20.9.** That is 1.3 above flat majority. It was a diagnostic and cannot count as a pass.
- **R2 agreement was better at ruling futures out than at confirming them.** It averaged +41.9 and +36.7 on unreachable options, but −17.3 and −4.3 on reachable ones, White and Black.
- Leaving out any single question never turned the result into a pass. Scoring all boards equally gives the same picture, 14.3 against 19.6.

**This test rests on few questions.** Only 13 for White and 4 for Black had both answers in the queen boards. The others were never reachable, or never asked, and are left out for every arm. Unseen two-ply views covered 3,030 of 18,081 White roots and 297 of 27,901 Black roots. Black's true answers included a role never seen with a rook on 9,287 roots, and White's on 1,482. Those roles cannot be predicted and are outside this score.

## What each part used

- **The owner's rule** built every role and both short views. It splits two boards only on a question that separates them, and 49,882 such separations were each backed by a specific move.
- **Carrying a rook answer to a queen is a guess.** The rule guarantees nothing across pieces, so this half does not test the rule itself.
- **Supplied by hand:** legal moves, check, mate and draw, the turn, and the look-ahead steps. The majority arms are ordinary counting. Whole numbers only in the learner, exact fractions in scoring, no gradients.

## Predictions made before the run

- Planning passes with 49,888 roles, the scramble fails, and errors fall sharply from R4 to R8: **held.**
- R2 beats the blind guess and R1: **held.** I leaned slightly toward a fail overall: **held, for a different reason.** I expected unseen queen views to be the problem. The cause was majority guessing where agreement stays silent.

## Run and limits

- Revision `23c35d79789a077d72c83475bd8c390d2a91a0ed`, run once, with no retry. All tests and the smoke check passed. About 6 seconds in total, 2.6 of them in the full stage. Peak 99 MiB. g++ 13.3.0, Python 3.12.3.
- One slip by me: I wrapped the command in a 110-second limit, shorter than the request's 29 minutes. The run finished long before it, so it changed nothing.
- **Checked independently.** After the run I recomputed the R2, R1, flat, flat majority and R2 majority scores with separately written code. All matched to three decimals. An earlier separate rook program gives the same role count at every step, the same 22,245 draws and the same longest mate, 32 plies. The shuffled arms and move-set errors were not recomputed.
- My review of rook figures shaped the scoring rule before the run. No queen board was opened earlier by me, and Astra reports the same.
- One small chess world. No Stockfish games and no claim about general strength.

[All figures](summary.json) · [Design and reviews](../../desk/156.md) · [Code](../../binary/CHESS-ROLES.md)
