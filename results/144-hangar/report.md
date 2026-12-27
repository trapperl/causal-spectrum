# 144 · Can sensory corrections beat the 75.8% Hangar champion?

**Yes, by a small margin on the same starts. Watching and listening raised timely exits from 356 to 368 of 500, with 21 wins gained and 9 lost.** One fixed change to the route did better still, at 387. So this run shows that sensing helps, but not that choosing by observation beats a better fixed route.

[Summary](summary.json) · [Request](../../requests/144-hangar.md) · [Design](../../binary/doom/HANGAR144.md)

| Question | Rule set before the run | Result | Outcome |
|---|---|---|---|
| Does 144 beat the champion on the same 500 starts? | More wins gained than lost by decision 544 | 21 gained, 9 lost | Met |
| Does it beat the earlier 379 of 500? | At least 380 | 368 | **Not met** |
| Does it beat the best fixed alternative? | Reported, no threshold | 54 gained, 73 lost | Behind by 19 |

These 500 starts were harder for the champion than its first set: 356 here against 379 there. The matched comparison is the fairer one.

## Scores

| 500 fresh starts | Exits by 544, primary | Exits by 640 |
|---|---:|---:|
| Unchanged champion | 356 (71.2%) | 356 |
| Best fixed alternative | **387 (77.4%)** | 387 |
| **144, with sight and sound** | 368 (73.6%) | 379 |

| Matched comparison at 544 | Gained | Lost | Net | Two-sided sign test |
|---|---:|---:|---:|---:|
| 144 against champion | 21 | 9 | +12 | 0.043 |
| Fixed alternative against champion | 81 | 50 | +31 | 0.009 |
| 144 against fixed alternative | 54 | 73 | −19 | 0.11 |

The lead over the champion is modest evidence. The gap to the fixed alternative could be chance.

## What worked

**It recognizes trouble very reliably, but late.** Alerts are a predicted risk of at least 70% on the unchanged champion, which missed 144 starts.

| Decision | Alerts | Correct alerts | Share of misses caught |
|---:|---:|---:|---:|
| 64 to 256 | 0 | 0 | 0% |
| 320 | 1 | 1 | 1% |
| 384 | 19 | 19 | 13% |
| 448 | 47 | 43 | 30% |
| **496** | **125** | **125** | **87%** |
| 528 | 123 | 123 | 86% |

At decision 496 it caught 125 of 144 misses without a single false alarm. That is about 48 decisions, or 5.5 seconds, before the end of the route.

**The last recovery worked every time it was used.** At decision 544 the model switched in 11 games that had already missed the primary deadline. All 11 then exited by 640. They earn no primary credit.

## Which corrections helped

144 switched in 77 of 500 games and kept the champion's route in 423.

| Switch at | Games | Wins gained | Wins lost | Win either way | No timely win either way |
|---:|---:|---:|---:|---:|---:|
| 320 | 21 | 8 | 6 | 6 | 1 |
| 384 | 11 | 1 | 1 | 8 | 1 |
| **448** | 34 | **12** | 2 | 6 | 14 |
| 544 | 11 | 0 | 0 | 0 | 11, all late exits |

Nearly all of the net gain came from decision 448. The corrections at 320 and 384 were close to even.

**A fixed change explains more than the choosing does.** Validation picked the correction at 448 as the best fixed plan. Used in every game, it gained 81 and lost 50. The adaptive player used it in only 34 games. It avoided most of the losses, but also most of the gains.

**There was no good fix at the moment it saw most clearly.** The practiced correction at 496 gained 4 and lost none in 160 training pairs, but was never chosen in the final test. Nothing at 528 improved a result, so that point was dropped.

## Training

- Landmarks were learned from 1,536 champion games, of which 1,123 exited by 544.
- Two rounds of 12 proposals at each of 10 points left corrections at 9 points.
- On 160 paired training starts most corrections, used blindly, lost more than they gained. Only 496 gained on balance by 544.
- Validation chose a risk threshold of 40% and a minimum of 2 supporting gains, the loosest risk setting on offer. On 160 validation starts that gave 4 gained and 2 lost by 544.

## Run

- Code `0a189d1558d364cc0a3b9bd7a48044d89578e87a`. Doom shareware 1.9, E1M1, skill 1, ViZDoom 1.3.3, NumPy 2.3.5, Python 3.12.3.
- All 177 tests passed with none skipped. The champion reproduced all 40 published outcomes checked.
- All 500 choices were reproduced from the observations before each switch. The first 12 starts, 36 games, were replayed with identical results. The frozen model was unchanged.
- 12,818 games in 16 minutes 47 seconds on the CPU, tests included, with 22 at a time. The largest single process used about 170 MB. Total memory was not measured. Private output was 7 MB. One run, no retries.
- Seeds were as requested. E1M2 and 14900000 to 14900019 were not used.
- Model SHA-256 `e3d01b2d83a17fd4544b3b78b1300138b58dfbb63cf1821ae598c70776fa145f`. The model and all button lists stay on the owner's machine.

## For the next design

1. **Start from the newer champion.** After this request was written, [more self-play](../hangar-selfplay/report.md) produced a fixed route that finished 490 of 500 different new starts.
2. **Move to a harder setting.** At 98%, skill 1 on Hangar has little room left. A higher skill or an unseen level should break a fixed route and give sensing something to do.
3. **Search hardest where the model sees best.** Risk at 496 is almost always right. Run far more than 24 proposals from those exact states, and allow corrections longer than the remaining route.
4. **Allow more than one switch,** so a late recovery can follow an earlier correction.

## Limits

One map, one difficulty and one starting route. The alert table was measured after scoring on the unchanged champion, as planned, and used a different threshold from the policy. No correction was made for multiple comparisons.
