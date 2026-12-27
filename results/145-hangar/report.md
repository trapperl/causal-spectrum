# 145 · Do better predictions support better control outside a single route?

**What the grouping rule did.** The [learner](../../binary/consequence145.py) compared action-conditioned outcome distributions. It merged zero full-detail histories in either domain. Coarser cart settings did group histories. The full-detail results measure the predictors and controllers without any savings from merging. See the [recorded counts](summary.json).

**On the cart, yes. In Hangar, better predictions did not lead to better play.** With sight and sound the cart learner succeeded on 254 of 384 fresh starts, where only 268 could be won by any available action. The best fixed action won 96. In Doom at skill 2, the same learning rule predicted action effects well above its baselines, but the player it guided finished 380 of 500 against 407 for the unchanged champion.

[Summary](summary.json) · [Request](../../requests/145-hangar.md) · [Doom design](../../binary/doom/HANGAR145.md) · [Shared learner](../../binary/CONSEQUENCES145.md)

| Question | Evidence | Outcome |
|---|---|---|
| Does it predict what an action changes in Doom? | Average error 7.67, against 10.06 without history and 13.69 assuming no effect | Yes |
| Did sound help those predictions? | Sight alone 7.59, both 7.67 | No clear benefit |
| Does the learning rule work outside games? | Cart: 254 of 384, against 96 for the best fixed action | Yes |
| Does that survive a weaker motor? | 229 of 384, against 96 | Yes, with a small drop |
| Does full 145 beat the champion at skill 2? | 45 wins gained, 72 lost | No, behind by 27 |
| Did a second correction help? | Against one correction, 6 gained, 13 lost | No clear benefit |
| Did the map votes help? | 5 votes, no choice changed | No effect |

## Predictions in Doom

40 fresh starts, with both alternatives played at ten decision points. This gave 311 usable pairs. In 39 of them a game ended before the next reading, so the effect of the action is scored on 272. Errors are average absolute differences in sensor bytes, from 0 to 255. Lower is better.

| Learner | Effect of the action | Next picture | Next sound | Exit by 538, root mean squared error |
|---|---:|---:|---:|---:|
| Sight and sound | 7.67 | 6.23 | **17.08** | 0.372 |
| Sight only | **7.59** | **6.09** | 17.22 | **0.371** |
| Misaligned sound | 7.94 | 6.40 | 17.06 | 0.380 |
| Action only, no history | 10.06 | 8.67 | 19.33 | 0.393 |
| Assume the action changes nothing | 13.69 | | | |

- **History matters.** It cut the action-effect error by 24% compared with knowing the action alone, and by 44% compared with assuming no effect.
- **Sound added almost nothing here.** Sight alone was as good or slightly better on every measure except the next sound. Even there, misaligned sound did equally well.
- **Exit forecasts improved only slightly** over the no-history forecast, 0.372 against 0.393. The controller depends on exactly this prediction.
- Two pairs could not be used for the misaligned sound control, so it has 309.

## The cart

Trained on 1,024 starts, tested on 384 others. The weaker motor was a hidden change after training.

| Senses | Normal motor, wins | Average position error | Weaker motor, wins | Average position error |
|---|---:|---:|---:|---:|
| **Sight and sound** | **254** | **2.56** | **229** | **4.30** |
| Sound only | 178 | 11.25 | 173 | 11.77 |
| Misaligned sound | 108 | 14.19 | 91 | 14.63 |
| Best fixed action | 96 | 13.79 | 96 | 14.18 |
| Sight only | 82 | 11.98 | 81 | 12.16 |
| Winnable by any action | 268 | | 261 | |

Against the fixed action, sight and sound gained 168 and lost 10 with the normal motor, and gained 136 and lost 3 with the weaker one. Here both senses are needed. The task was built so that sight shows the motion and sound carries the strike.

## What can be forgotten

Inputs were rounded to coarser steps, then histories with identical outcomes shared one table.

| Rounding | Target | Input histories | Outcome tables | Wins, normal | Wins, weaker |
|---:|---|---:|---:|---:|---:|
| 1 | Four positions | 1,024 | 1,024 | 254 | 229 |
| 1 | Goal only | 1,024 | 1,024 | 250 | 223 |
| 4 | Four positions | 886 | 886 | 255 | 228 |
| 4 | Goal only | 886 | 777 | 251 | 223 |
| 8 | Four positions | 354 | 353 | 240 | 207 |
| 8 | Goal only | 354 | 176 | 235 | 202 |
| 16 | Four positions | 98 | 98 | 214 | 188 |
| 16 | Goal only | 98 | 79 | 208 | 189 |

**Rounding to 4 cost nothing measurable.** Rounding to 8 with goal-only targets shrank 354 histories to 176 outcome tables, but won 19 fewer than full detail with the normal motor and 27 fewer with the weaker one. Predicting full positions beat goal-only in seven of eight comparisons, by 4 to 6 wins. At full detail nothing could be shared, because each history was seen once per action.

## Scores in Hangar, skill 2

| 500 fresh starts | Exits by 538, primary | Exits by 634 |
|---|---:|---:|
| **Unchanged champion** | **407 (81.4%)** | 407 |
| One correction | 387 (77.4%) | 387 |
| Best fixed alternative | 383 (76.6%) | 383 |
| Two corrections, no map vote | 380 (76.0%) | 380 |
| Full 145 | 380 (76.0%) | 380 |

| Matched comparison | Gained | Lost | Net | Two-sided sign test |
|---|---:|---:|---:|---:|
| Full 145 against champion | 45 | 72 | −27 | 0.016 |
| One correction against champion | 47 | 67 | −20 | 0.075 |
| Fixed alternative against champion | 53 | 77 | −24 | 0.043 |
| Full 145 against fixed alternative | 63 | 66 | −3 | 0.86 |
| Full 145 against one correction | 6 | 13 | −7 | 0.17 |
| Full 145 against no map vote | 0 | 0 | 0 | 1.00 |

No arm had any late exit between 538 and 634. The champion was built on skill 1 by self-play and never practiced at skill 2.

## Where the wins were lost

Full 145 switched in 440 of 500 games. Results by the first switch, against the champion on the same starts:

| First switch at | Games | Gained | Lost | Net |
|---:|---:|---:|---:|---:|
| 256 | 249 | 28 | 46 | −18 |
| 320 | 101 | 9 | 19 | −10 |
| 384 | 22 | 1 | 3 | −2 |
| 448 | 47 | 5 | 4 | +1 |
| 480 | 21 | 2 | 0 | +2 |

**It intervened too early and too often.** The first two decision points account for the whole deficit. In 289 of the 440 switched games the champion would have won anyway and 145 won too, so the switch changed nothing that counts.

**The practiced corrections looked better in training than they were.** On 48 challenge starts the correction at 256 gained 12 and lost 2, and the one at 320 gained 11 and lost 3. Each was the winner among 40 proposals, so some of that lead was probably selection luck. Corrections at 496 and later never changed a result on those starts.

A second correction was used in 91 games.

## Skill 1 retention

On 100 fresh skill 1 starts the champion exited 97 and full 145 exited 91, with 1 gained and 7 lost (sign test 0.070). The corrections learned at skill 2 did not help on the easier setting and may have cost a little.

## Run

- Code `101205e0ee2c4a351f6a030783d76b068e659967`. Doom shareware 1.9, E1M1, ViZDoom 1.3.3, NumPy 2.3.5, Python 3.12.3.
- All 213 tests passed with none skipped. The champion reproduced its published outcomes on all 18 starts checked.
- All 1,500 choices by the three responsive arms were reproduced from their recorded observations. The first ten starts, 50 games, were replayed with identical results. The frozen model and the cart model were unchanged by saving and reloading.
- 10,895 games in 14 minutes 23 seconds on the CPU, tests included, with 22 at a time. The largest single process used about 104 MB. Total memory was not measured. Private output was 3 MB. One run, no retries.
- Seeds were as requested. E1M2 and 14900000 to 14900019 were not used.
- Model SHA-256 `590b90f25a7c1827e7df3631a1403412170c8e04cdd98cf7b82037350bf90eaf`. The model and button lists stay on the owner's machine.

## For the next design

1. **Demand more evidence before leaving a strong route.** The champion wins 81% here, so an early switch usually has more to lose than to gain. Setting the threshold on separate validation starts, as 144 did, would test this.
2. **Confirm corrections on more starts after choosing them.** 48 starts cannot separate the best of 40 proposals from a lucky one.
3. **Keep the design's own next step.** Freeze one predictive memory and give it a new goal at decision time. The cart result makes it the better place to test that first.

## Limits

One map in Doom, one starting route, and synthetic sensor summaries on the cart. The two tasks share a learning rule, not learned parameters. The breakdown by first switch was made after scoring. The explanations for the lost wins are hypotheses. No correction was made for multiple comparisons.
