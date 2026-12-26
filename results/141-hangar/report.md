# 141 · Can the player learn from practice and finish Hangar?

**Not yet. The practiced model finished none of its 16 fresh games, so the immediate goal was not met.** Practice did find ways to win: 10 small button changes turned a replay that did not finish into a clean exit. The model then mostly used a change that had worked only once.

[Summary](summary.json) · [Request](../../requests/141-hangar.md) · [Design](../../binary/doom/HANGAR141.md)

## Fresh starts, the main test

| 16 games each | Exits | Deaths | Timeouts | Median decisions |
|---|---:|---:|---:|---:|
| **141, with practice** | **0** | 13 | 3 | 1,787 |
| 140, without practice | 0 | 13 | 3 | 1,539 |
| Fixed playback | 1 | 14 | 1 | 620 |

- 141 lasted longer than 140 in 8 of 16 pairs and shorter in 8. There is no sign that practice improved survival.
- 141 outlasted playback in 15 of 16. The other pair is playback's win at decision 551, where 141 left the recorded buttons at 264 and timed out.

The two earlier failures and the two turned starts, scored separately, also gave 0 exits for all three players.

## What practice taught

| Practice | |
|---|---:|
| Paired changes tested, with identical histories up to the change | 112 |
| Rejected pairs | 0 |
| Better, worse, equal | 34, 72, 6 |
| Changes that reached the exit | 10, on 7 of 14 seeds |
| Seeds where the unchanged replay already won | 2 of 16 |
| Practice games played by the model | 9 deaths, 7 cuts, 0 exits |
| Near-death labels | 216 |
| Successful recovery examples | 0 |

All changes began at step 263 or 264, near the doorway. The same change was scored separately at each step:

| Change | At 263: mean score, exits | At 264: mean score, exits |
|---|---:|---:|
| Sprint for three decisions | +58, 1 of 4 | **−30, 0 of 10** |
| Pause for one decision | −3, 0 of 4 | **+72, 3 of 10** |
| Stop walking for four | +57, 1 of 4 | +52, 2 of 10 |

**In 17 of the 20 scored games the model chose the sprint.** Its support at 263 was one win and three scores near or below zero. One decision later the same sprint scored worse in all ten trials. Step 263 comes first and starts a 12-decision wait, so the better-supported pause at 264 was not the opening change in any scored game. These comparisons were made after the run, and each count is small.

## Where games were lost

- **Loops.** On fresh seed 14720007, 141 spent about 4,890 of 5,250 decisions around route steps 420 to 439, repeating 425 to 430. On seed 14500001 it repeated steps 233 to 238. Every view matched its expected successor, so the loop counted as success. The repeat detector looks for at most two places in eight decisions, and these loops have six.
- **False exits.** 141 and 140 each tried the exit once, and neither opened. The views leading up to it had errors of 10 to 14, against 0 on the demonstrated run. The place was probably misrecognized.
- **Deaths.** 13 of 16 fresh games, the same as without practice. The learned survival rule acted 0 to 27 times per fresh game.

## Calibration

With the recorder's seed order, fixed playback and 141 both matched all 551 pictures and exited at 551. The mismatch in 140 is fixed. 141 pressed exactly the recorded buttons, so this earns no test credit.

## Every game

Ending and decisions, limit 5,250. The last two columns count 141's use of paired lessons and of the survival rule.

| Group | Seed | 141 | 140 | Fixed playback | Lessons | Survival |
|---|---|---|---|---|---:|---:|
| Fresh | 14720001 | timeout, 5,250 | death, 982 | **exit, 551** | 4 | 8 |
| Fresh | 14720002 | death, 1,908 | timeout, 5,250 | death, 617 | 8 | 20 |
| Fresh | 14720003 | death, 2,779 | death, 2,845 | death, 694 | 3 | 15 |
| Fresh | 14720004 | death, 1,355 | death, 817 | death, 613 | 3 | 11 |
| Fresh | 14720005 | death, 915 | death, 1,660 | death, 613 | 3 | 27 |
| Fresh | 14720006 | death, 1,666 | death, 1,036 | death, 619 | 3 | 22 |
| Fresh | 14720007 | timeout, 5,250 | death, 921 | death, 688 | 3 | 0 |
| Fresh | 14720008 | death, 932 | death, 1,230 | timeout, 5,250 | 3 | 14 |
| Fresh | 14720009 | death, 2,220 | timeout, 5,250 | death, 607 | 7 | 23 |
| Fresh | 14720010 | death, 1,014 | death, 1,418 | death, 647 | 6 | 23 |
| Fresh | 14720011 | death, 2,548 | death, 1,204 | death, 612 | 6 | 12 |
| Fresh | 14720012 | death, 3,399 | death, 3,059 | death, 593 | 3 | 25 |
| Fresh | 14720013 | death, 1,582 | death, 968 | death, 1,329 | 3 | 8 |
| Fresh | 14720014 | death, 1,387 | death, 2,256 | death, 701 | 6 | 14 |
| Fresh | 14720015 | timeout, 5,250 | death, 2,409 | death, 620 | 4 | 24 |
| Fresh | 14720016 | death, 1,175 | timeout, 5,250 | death, 643 | 7 | 19 |
| Previous | 14500001 | timeout, 5,250 | death, 1,174 | death, 664 | 3 | 3 |
| Previous | 14500002 | death, 1,573 | death, 1,312 | death, 623 | 3 | 17 |
| Turned | 14720001 | death, 821 | death, 1,779 | death, 714 | 3 | 18 |
| Turned | 14720002 | death, 838 | death, 966 | death, 617 | 8 | 11 |

There were no cuts or ambiguous endings in these 60 games.

## Run

- Code `e1840f861219cd90cfbcad5ff0db49cb4ade01c6`. Doom shareware 1.9, E1M1, skill 1, ViZDoom 1.3.3, NumPy 2.3.5, Python 3.12.3.
- All 89 tests passed with none skipped, including the four live checks. All 106,913 scored decisions were reproduced in the offline audit.
- The base used one human exit and 4,096 practice decisions. 141 added 70,528 decisions of paired comparisons and 23,631 of its own play.
- Seeds: smoke 13901000, base practice 13901001 to 13901004, validation 14001000, pairs 14700001 to 14700016, own play 14710001 to 14710016.
- The command took 9 minutes 24 seconds on the CPU and stored 3.9 GB locally. One run, no retries.
- Checkpoint SHA-256: 141 `14502525fc61cbe238134abbbec5cb1c0229431f585ac42bd1d4daaad64d339e`, 140 control `22c2477f0070b76605f46cff851e759de0898bc4a0344fa73fd639c510634612`. Both stay on the owner's machine.
- E1M2 and seeds 14900000 to 14900019 were not used.

## For the next design

1. **Pool evidence from neighboring steps** and require more than one win before using a change. Steps 263 and 264 are 114 ms apart but learned opposite lessons about the sprint.
2. **Keep the winning practice runs.** Ten changed replays and two unchanged ones reached the exit, and none was stored as a new route. Only wins from the model's own play are kept, and there were none. These would be extra demonstrations with different soldier behavior, at no cost to the owner.
3. **Catch longer loops.** Count repeat visits to the same route segment, whatever the cycle length.
4. **Ask for a closer match before trying the exit.**

## Limits

One map, one demonstration and 16 fresh starts. Zero of 16 against one of 16 does not separate the players. 141 had far more practice than 140, and its three changes were tested together, so their separate effects are unknown. The scores and thresholds are supplied rules.
