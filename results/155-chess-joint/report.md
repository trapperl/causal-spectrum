# 155 · Combinations of facts in close chess choices: results

**The learned combinations changed moves, but they did not make the player stronger.** The full player scored below all three others. It lost to the same player without combinations by 70 doubled points, more than twice the paired spread on both estimates. This is one training run and one way of building combinations.

| Player | Rated W/D/L | Doubled points of 1,280 | Score |
|---|---|---|---|
| **Full**, facts and combinations | 288/7/345 | **583** | 45.5% |
| Single, the same facts with no combinations | 321/11/308 | 653 | 51.0% |
| Immediate, no look at replies | 299/11/330 | 609 | 47.6% |
| Base, frozen 154 player | 310/13/317 | 633 | 49.5% |

| Question | Answer |
|---|---|
| Did any combinations pass confirmation? | **Yes.** 15 products, 8 of them using at least one reply fact |
| Did "both on the same reply" pass? | **No.** None of the 15 is a same-reply term |
| Better choices on untouched forks? | **Slightly, against base.** The combinations themselves added no clear gain over single facts |
| Changed first decisions, of 256 | **Yes.** 84 against base, 22 against single, 17 against immediate |
| Ahead of base, single and immediate? | **No.** Behind by 50, 70 and 26 |

**There is no scrambled comparison.** Astra pointed this out after the run began, and my code review missed it. Even a win could not have shown that the *right* combinations mattered.

## Where the mathematics entered

- **It proposed the combinations.** For two yes/no facts, any sum of separate effects makes a certain four-way contrast zero. A nonzero contrast that repeated in separate games proposed a product.
- **It did not find the central case.** The design's example is one reply that both takes a piece and gives check, against two replies that each do one. Terms that separate those cases were available, and none was kept.
- **Counting did the rest.** Averages of game results set the size of every term. The basic facts were supplied by hand. No gradients, backpropagation or decimals in learning or play.
- This is an adaptation to noisy results. It does not test the exact rule in [context.md](../../docs/context.md).

## What it learned

360,464 attempts gave 264,023 usable forks after removing 310 repeats: 132,184 to fit, 79,193 to confirm and 52,646 untouched.

The full player kept 21 single facts and 15 products. The immediate player kept 18 and 11. The 15 products:

- *No reply facts:* forward × frees a slider, capture × check, king × attacks an enemy, queen × near the enemy king, knight × pawn cover, bishop × destination guarded, castle × ahead
- *One reply fact:* guards a friend × reply guarded, attacks several × reply exposed, origin attacked × reply threatens the mover, origin guarded × reply takes the mover, reach up × reply checks, pawn × reply near king, rook × reply advances
- *Two reply facts:* reply attacks another piece × reply by a pawn

Castle × ahead rests on few forks, 41 in its smallest fitting cell and 39 in confirmation.

**Untouched forks, 52,646 of them**

| Player | Switches | Better | Worse | Tied | Gain, doubled points |
|---|---|---|---|---|---|
| Full | 15,043 | 13,790 | 12,765 | 26,091 | **+267** |
| Single | 10,131 | 13,746 | 12,809 | 26,091 | +198 |
| Immediate | 13,510 | 13,765 | 12,790 | 26,091 | +268 |
| Base | 0 | 13,596 | 12,959 | 26,091 | 0 |

The gain is about half a doubled point per 100 forks. Full and single chose differently on 7,050 forks, and full gained only 69 more. By my rough estimate that is within chance. Full did no better than immediate, so looking at replies added nothing measurable here.

## By rating (W/D/L, 128 games each)

| Player | 1320 | 1400 | 1500 | 1600 | 1700 |
|---|---|---|---|---|---|
| **Full** | 91/1/36 | 82/1/45 | 56/0/72 | 30/4/94 | 29/1/98 |
| Single | 92/1/35 | 91/5/32 | 64/2/62 | 38/0/90 | 36/3/89 |
| Immediate | 90/2/36 | 91/1/36 | 55/2/71 | 34/2/92 | 29/4/95 |
| Base | 88/4/36 | 93/3/32 | 60/1/67 | 30/4/94 | 39/1/88 |

Full also played the skill settings: 91/3/34 at skill 0, 23/3/102 at skill 3 and 8/1/119 at skill 5.

## Paired openings (320 pairs, both colors)

| Full against | Better | Tied | Worse | Difference | Spread, by pair | Spread, by opening |
|---|---|---|---|---|---|---|
| Single | 77 | 132 | 111 | **−70** | 31.7 | 33.0 |
| Immediate | 83 | 146 | 91 | −26 | 31.1 | 31.0 |
| Base | 82 | 137 | 101 | −50 | 34.1 | 35.3 |

- The rule set beforehand covers leads, not deficits. Applied the same way, only the loss to single passes twice both spreads, and only narrowly. It is one of several comparisons.
- Single finished 20 above base. That is well inside its spread (30.9 and 29.7), so it is **not** a shown improvement. I computed this comparison after the run.

## Why better forks did not mean better play

The run does not settle this. The clearest mismatch is that forks were finished by the 154 player against itself at depth two, while matches were against Stockfish at depth four. A small average gain in the first need not carry over to the second.

## Cost of the extra choice

| Player | Eligible decisions | With evidence | Switched | Time per move |
|---|---|---|---|---|
| Full | 19,840 | 19,001 | 5,567 | 15.4 ms |
| Single | 19,598 | 18,484 | 3,813 | 14.8 ms |
| Immediate | 20,748 | 19,624 | 5,205 | 14.4 ms |
| Base | 19,575 | 0 | 0 | 13.9 ms |

Rated games only. The choice was available and active on most turns, so the result is not down to a lack of chances to act.

## Predictions made before the run

- Several products would pass: **held.**
- The gain on untouched forks would be small: **held.**
- No shown lead over single: **held.** I did not predict that full would fall clearly behind it.
- I was unsure about base. Full finished behind it, inside twice the spread.

## Run and limits

- Revision `59a44bc850a87da9396803194c03bf2ec031298b`, run once, with no retry, resume or deviation. Astra designed 155 and wrote the code. Claude Code wrote the request, ran it and wrote this report.
- All tests and the smoke check passed. About 36 minutes in total, 15 of them collecting forks. Peak memory was not recorded. Ryzen 9 7950X3D, g++ 13.3.0, Node 22.23.4, Python 3.12.3.
- Stockfish 19, 1 thread, 16 MiB hash, 50 ms per move, no tablebases, 8 matches at once. Two short single-thread checks for the 156 review, about 2 and 5 seconds, ran on the machine during the matches.
- The audit replayed all 2,944 games. Base matched the separate 154 program on all 256 checked decisions, and its 633 is close to the 635 in 154.
- 54,144 of the 528,046 retained continuations stopped at the 240-ply training limit and counted as draws, about 10%.
- One training run and reused openings. This is not a human rating.

[Totals and terms](summary.json) · [Changed moves and paired results](impact.json) · [All 2,944 games](games.json.gz). Learned values and logs stay on the owner's machine.
