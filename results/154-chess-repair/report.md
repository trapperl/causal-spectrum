# 154 · Chess repair: results

**Sharing evidence made the player far stronger than either control. The owner's mathematics chose what to share, but the final player kept only piece kind and left-right mirroring. The finer classes added nothing here.** The new player also lost to the original player, and missed the historical 748.

| Player | Rated W/D/L | Doubled points of 1,280 | Score |
|---|---|---|---|
| **Repaired** | 310/15/315 | **635** | 49.6% |
| Separate addresses | 76/2/562 | 154 | 12.0% |
| Shuffled | 36/4/600 | 76 | 5.9% |
| Original, replayed now | 369/13/258 | 751 | 58.7% |
| Original, historical | 368/12/260 | 748 | 58.4% |

| Check | Result |
|---|---|
| Sharing changed first moves, of 256 | **Yes.** 155 against separate addresses, 194 against shuffled |
| Beat both controls | **Yes.** By 481 and 559 doubled points |
| Beat the original under the same load | **No.** Behind by 116 |
| Reached 748 | **No.** 635, short by 113 |

The original scored 751 this time against 748 before, so the match conditions were comparable.

## Where the mathematics entered

- **It built the choices.** Refining addresses by where their moves lead gave partitions of 6, 115, 150, 167, 175, 178 and 184 classes. It used the supplied movement rules, so the 6 classes recover the known piece kinds.
- **Self-play then settled on no position sharing beyond mirroring.** The reported player has 184 position classes, which are exactly the 184 mirror pairs. No address used evidence from a different, non-mirrored square to judge position. The seed 21 run kept 4 further merges and was not matched.
- **The mirror control is the same player.** It changed 0 of 256 first moves. So this run gives **no evidence that sharing beyond piece kinds and mirroring helps**. Piece kind alone changed 191.
- **An early version did share more widely.** The development check kept 87 merges beyond mirroring after 6,144 games. The final player learned from 622,592. One reading is that wide sharing helps when evidence is scarce. This run did not test that.
- **Counting did the rest.** Wins, draws and losses were counted at each address and turned into a value by a supplied whole-number formula. No gradients, backpropagation or decimals.

## Reading the controls

- **Shuffled is a low bar.** It mixes piece kinds, so it also scrambles what a queen or a pawn is worth.
- **Separate addresses is the better comparison, with a limit.** It splits 129,795 observations about piece worth over the squares where they occurred, so each square has little evidence. I expect much of the gap comes from sharing piece worth by kind. The run does not separate that from mirroring.
- All three players used games chosen by the repaired player. The controls did not learn from their own games.

## By rating (W/D/L, 128 games each)

| Player | 1320 | 1400 | 1500 | 1600 | 1700 |
|---|---|---|---|---|---|
| **Repaired** | 104/3/21 | 87/3/38 | 60/2/66 | 30/4/94 | 29/3/96 |
| Separate addresses | 31/1/96 | 25/1/102 | 14/0/114 | 3/0/125 | 3/0/125 |
| Shuffled | 15/2/111 | 14/2/112 | 3/0/125 | 2/0/126 | 2/0/126 |
| Original, replayed now | 101/1/26 | 99/2/27 | 74/1/53 | 50/4/74 | 45/5/78 |

The repair matched the original at 1320 and fell behind from 1400 up.

| Setting | Repaired | Original, historical |
|---|---|---|
| skill 0 | 94/3/31 | 103/4/21 |
| skill 3 | 26/3/99 | 21/3/104 |
| skill 5 | 6/1/121 | 13/3/112 |

## Paired openings (320 pairs, both colors)

| Repaired against | Better | Tied | Worse |
|---|---|---|---|
| Separate addresses | 200 | 104 | 16 |
| Shuffled | 210 | 105 | 5 |
| Original | 73 | 125 | 122 |

## Training

| Seed | Rounds | Games | Games used to learn | Promotions |
|---|---|---|---|---|
| 21 | 303 | 1,105,344 | 620,544 | 23 |
| **22, reported** | 307 | 1,119,936 | 628,736 | 19 |

The reported player was promoted in round 304 and uses 622,592 of its learning games. Both runs started from zero and saw no Stockfish or human games.

## Predictions made before the run

I expected it to beat shuffled easily, to beat separate addresses by less, and to lose to the original and miss 748. All held. The margin over separate addresses was larger than I expected.

## Run and limits

- Revision `349cf3029c9e0c7d4309ff6ab034c32e5502a8fa`, run once, no retry or resume. All tests and the smoke check passed.
- 38 minutes 19 seconds in total, 15 of them training. Peak 318 MiB in one process. Ryzen 9 7950X3D, g++ 13.3.0, Node 22.23.4, Python 3.12.3.
- Stockfish 19, 1 thread, 16 MiB hash, 50 ms per move, no tablebases, 8 matches at once for every player. Other light programs were open on the machine.
- The audit replayed all 2,944 games and confirmed every move and result. It also reproduced the player's 256 first moves.
- One training run is reported, with reused openings. This is not a human rating.
- No deviations from the request.

[Totals](summary.json) · [Changed moves and paired results](impact.json) · [All 2,944 games](games.json.gz). Learned values and logs stay on the owner's machine.
