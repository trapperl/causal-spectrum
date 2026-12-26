# 143 · Can a player learn when to change course and finish Hangar?

**Yes to finishing, not yet to finding its own way. The model finished 2 of 24 fresh games, the first fresh Hangar exits by a trained checkpoint in this series.** Both used the human's buttons unchanged, on starts that plain playback also won. There was no net gain over playback.

[Summary](summary.json) · [Map data](map.json) · [Request](../../requests/143-hangar.md) · [Design](../../binary/doom/HANGAR143.md)

| Question | Rule set before the run | Result | Outcome |
|---|---|---|---|
| Can 143 finish a fresh game? | At least one real exit | 2 of 24 | Met |
| Does it keep the wins playback already had? | Reported, no threshold | 2 of 2 fresh, 5 of 5 known | All kept |
| Does it beat playback? | More fresh wins gained than lost | 0 gained, 0 lost | **Not met** |

## Scores

| Group | Games each | 143 | 142 | Human playback |
|---|---:|---:|---:|---:|
| **Fresh** | 24 | **2** | 0 | 2 |
| Known playback wins | 5 | 5 | 0 | 5 |
| Turned start | 2 | 1 | 0 | 1 |

On fresh starts 143 had 20 deaths and 2 timeouts, 142 had 21 and 3, and playback had 22 deaths.

| Fresh win by 143 | Playback also won | Buttons that differed |
|---|---|---:|
| 15020004 | Yes | 0 |
| 15020013 | Yes | 0 |

## What worked

- **Keeping the route by default.** 143 preserved every win that playback had. 142 lost all of them.
- **Refusing a bad change.** The proposed change at decision 264 was the same pause that misled 142. In 24 paired practice games it won 0 while the unchanged buttons won 4, with 20 ties. All 24 pairs were eligible. The gate refused it in every fresh and known-win game, always for insufficient advantage.
- **The map now steers.** It changed 10,618 moves across the 22 fresh games that 143 lost. In 142 it steered none.

## Why it did not beat playback

**Recovery started too late.** This was read from the traces after the run. In 20 of the 22 fresh losses the model followed the recorded buttons to the very end and began recovering only at decision 552, when none were left. In the other two it began at decisions 368 and 472. It had probably left the route well before that.

**Recovery did not find the way back.** It rejoined the route twice, in 15020001 and 15020021, and lost both games. Two games circled until the time limit, with searches of 4,609 and 4,699 decisions. 143 outlasted playback in 15 of the 22 losses and died sooner in 7.

**The turned starts did not test orientation.** The orientation correction never triggered. The turned start that 143 won was also won by playback, with the same buttons after the forced turn.

## The map

| Over 24 fresh games | |
|---|---:|
| Estimated regions per game | 71 to 138 |
| Returns to an estimated region, per game | 6 to 483 |
| Moves changed by a graph route | 7,691 |
| Moves changed by projection | 2,925 |
| Moves changed by a rejoin | 2 |
| Escape moves, counted separately | 1,681 |
| Decisions with a confident location | 7,866 of 28,273 |
| Decisions with more than one possible location | 11,543 of 28,273 |

- 142 made 461 to 3,395 landmarks per game, so grouping views into regions produced a far smaller map.
- Summed over games, the final region labels were 1,050 unknown, 736 corridor, 332 room and 35 doorway. These are estimates from the path traveled. They were not compared with the real level.
- [map.json](map.json) shows seed 15020004, a fresh win on unchanged buttons.

## Every game

Ending and decisions, limit 5,250. The last four columns describe 143.

| Group | Seed | 143 | 142 | Human playback | Regions | Returns | Moves changed by map | Rejoins |
|---|---|---|---|---|---:|---:|---:|---:|
| Fresh | 15020001 | death, 1,136 | death, 2,189 | death, 693 | 108 | 44 | 342 | 1 |
| Fresh | 15020002 | death, 731 | timeout, 5,250 | death, 653 | 87 | 12 | 96 | 0 |
| Fresh | 15020003 | death, 808 | death, 1,586 | death, 816 | 93 | 20 | 113 | 0 |
| Fresh | 15020004 | **exit, 551** | death, 694 | **exit, 551** | 71 | 6 | 0 | 0 |
| Fresh | 15020005 | death, 610 | death, 2,208 | death, 612 | 79 | 10 | 48 | 0 |
| Fresh | 15020006 | death, 852 | death, 1,810 | death, 635 | 90 | 30 | 193 | 0 |
| Fresh | 15020007 | death, 639 | death, 1,072 | death, 620 | 76 | 9 | 79 | 0 |
| Fresh | 15020008 | timeout, 5,250 | death, 1,298 | death, 601 | 138 | 483 | 3,173 | 0 |
| Fresh | 15020009 | death, 1,406 | death, 1,545 | death, 1,863 | 115 | 72 | 469 | 0 |
| Fresh | 15020010 | death, 641 | death, 2,584 | death, 637 | 75 | 11 | 73 | 0 |
| Fresh | 15020011 | death, 639 | death, 830 | death, 591 | 77 | 7 | 79 | 0 |
| Fresh | 15020012 | death, 611 | death, 1,083 | death, 609 | 76 | 10 | 52 | 0 |
| Fresh | 15020013 | **exit, 551** | death, 1,659 | **exit, 551** | 71 | 6 | 0 | 0 |
| Fresh | 15020014 | death, 673 | death, 816 | death, 695 | 75 | 10 | 101 | 0 |
| Fresh | 15020015 | death, 1,106 | timeout, 5,250 | death, 2,053 | 113 | 43 | 292 | 0 |
| Fresh | 15020016 | death, 625 | death, 1,608 | death, 611 | 74 | 10 | 64 | 0 |
| Fresh | 15020017 | death, 624 | death, 1,360 | death, 605 | 74 | 8 | 55 | 0 |
| Fresh | 15020018 | death, 715 | death, 1,327 | death, 728 | 81 | 14 | 95 | 0 |
| Fresh | 15020019 | death, 659 | death, 1,552 | death, 627 | 81 | 11 | 77 | 0 |
| Fresh | 15020020 | death, 769 | death, 1,035 | death, 719 | 91 | 12 | 119 | 0 |
| Fresh | 15020021 | timeout, 5,250 | death, 1,136 | death, 590 | 117 | 461 | 3,869 | 1 |
| Fresh | 15020022 | death, 1,024 | death, 864 | death, 663 | 105 | 40 | 290 | 0 |
| Fresh | 15020023 | death, 1,733 | timeout, 5,250 | death, 714 | 97 | 26 | 856 | 0 |
| Fresh | 15020024 | death, 670 | death, 1,449 | death, 702 | 89 | 13 | 83 | 0 |
| Retention | 14820005 | **exit, 551** | death, 755 | **exit, 551** | 71 | 6 | 0 | 0 |
| Retention | 14820006 | **exit, 551** | death, 4,215 | **exit, 551** | 71 | 6 | 0 | 0 |
| Retention | 14820009 | **exit, 551** | death, 1,307 | **exit, 551** | 72 | 8 | 0 | 0 |
| Retention | 14820014 | **exit, 551** | timeout, 5,250 | **exit, 551** | 74 | 7 | 0 | 0 |
| Retention | 14820015 | **exit, 551** | timeout, 5,250 | **exit, 551** | 71 | 6 | 0 | 0 |
| Turned | 14820005 | **exit, 552** | death, 2,071 | **exit, 552** | 72 | 5 | 0 | 0 |
| Turned | 14820006 | death, 821 | death, 1,992 | death, 643 | 95 | 26 | 112 | 0 |
The first turned start was turned left and the second right.

## Run

- Code `cfeab78f44a2778972380b3818e46ae944ffcc1d`. Doom shareware 1.9, E1M1, skill 1, ViZDoom 1.3.3, NumPy 2.3.5, Python 3.12.3.
- All 143 tests passed with none skipped. All 93 scored games and their 120,785 decisions were reproduced in the offline audit. Both frozen checkpoints were unchanged.
- Calibration on the recording seed matched all 551 pictures and exited, for playback and for 143. This earns no test credit.
- The command took 18 minutes 26 seconds on the CPU and stored 4.8 GB locally. The largest single process used about 100 MB. One run, no retries.
- Other work shared the computer for much of the run, so its timings are not a clean speed measurement. The game advances only when the player acts, so this does not change a game's result.
- E1M2 and 14900000 to 14900019 were not used.
- Checkpoint SHA-256: 143 `d9500c57486d60b27726741ee9c39dc00038188c107f9d3debbc146d9ef0573e`, 142 control `ce5af92ab01c372917a428abfeca1745aef9a10510094f6c7dd6d322e1c5cc8d`. The 142 control matches the published 142 run exactly. Both stay on the owner's machine.

## For the next design

1. **Practice on far more games, in parallel.** This is the project owner's suggestion. The gate judged one idea on 24 starts. Try many changes at many points on the route, over thousands of starts, and recheck the winners on starts they were not chosen on.
2. **Notice drift sooner.** Waiting for the recording to end leaves no route to rejoin. The tolerance is learned only from winning games and then needs 24 bad windows in a row, so check it against known losing games too.
3. **Practice the recovery itself.** Rejoining never led to a win. Start practice games from places where the route commonly breaks.
4. **Use more test starts.** Playback won 2 of 24 here, 5 of 16 in 142 and 1 of 16 in 141. Samples this small cannot rank close players.

## Limits

One map, one human demonstration and 24 fresh starts. Several changes were tested together, so no single part can be credited. The explanations come from traces read after the run and have not been tested. No correction was made for multiple comparisons.
