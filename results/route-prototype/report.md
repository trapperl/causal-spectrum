# Route-following prototype for Hangar (E1M1)

**The route follower finished Hangar from the normal start in 1 of 24 games. Blind replay of the human's buttons finished 2 of 24, so following by sight is not better than replay yet.**

This is a separate prototype made before request 140 arrived, not a run of it. It tries three ideas: tell places apart by the moments that led to them, lose trust in links that don't bring the expected view, and finish a recovery maneuver once it starts. Memory is two human runs that reached the exit (551 and 562 decisions). Everything is integer; there are no gradients.

## Results

Every row uses the same 24 seeds, 14600001 to 14600024. A game that reaches the decision limit counts as "cut".

| Player | Start | Limit | Exits | Deaths | Other |
|---|---|---:|---:|---:|---|
| Blind replay of run 1 | normal | 2,000 | 2 | 0 | 22 ran out of buttons |
| `first` | normal | 2,600 | 1 | 12 | 11 cut |
| Second version (code not kept here) | normal | 2,000 | 0 | 20 | 4 cut |
| Pursue + bump + fight, before steadier steering | normal | 2,000 | 0 | 14 | 10 cut |
| Pursue only, before steadier steering | normal | 2,000 | 0 | 20 | 4 cut |
| No additions, before steadier steering | normal | 2,000 | 0 | 20 | 4 cut |
| Fight only, before steadier steering | normal | 2,000 | 0 | 18 | 6 cut |
| Pursue + bump, before steadier steering | normal | 2,000 | 0 | 21 | 3 cut |
| `route` | normal | 1,600 | 0 | 14 | 10 cut |
| `plain` | normal | 1,600 | 0 | 13 | 11 cut |
| `steady3` | normal | 1,600 | 0 | 16 | 8 cut |
| `plain3` | normal | 1,600 | 0 | 17 | 7 cut |
| Blind replay of run 1 | 12 random decisions | 1,600 | 0 | 0 | 24 ran out of buttons |
| `route` | 12 random decisions | 1,600 | 0 | 5 | 19 cut |

- The follower's one exit is seed 14600003, at decision 1,485. It gave the same result when repeated.
- Replay's exits are seeds 14600004 and 14600023.
- *Pursue* steers toward the remembered view ahead, *bump* sidesteps when walking forward changes nothing, and *fight* turns toward movement and shoots after a red flash.

## What works

Place recognition follows the recording closely while the game plays out as recorded. In the last four normal-start variants, the view first stayed unfamiliar for ten looks between decisions 196 and 292, mostly at about 200, 260 or 267.

## Why it leaves the route

The recorded buttons depend on what the human was facing. Two games were checked by comparing pictures:

- **About decision 267:** in the recording a soldier blocks a doorway while the human holds forward and fires. In the model's game he dies sooner. The model still holds forward and walks into a wall.
- **About decision 200:** a barrel has exploded in the recording but not in the model's game. The two runs drift apart from there.

One turning tap is about 7 degrees, or 3.5 picture blocks. Correcting errors of that size or smaller makes the player zigzag.

## Suggestions for the next design

1. Tie each move to what it answered (enemy ahead, door shut, path clear) and the view it should lead to.
2. Learn from the model's own games. The prototype learns nothing from its wins or deaths.
3. Record more human runs in which the fights go differently.

## Limits

- One or two wins in 24 is too few to rank replay against the first version.
- Decision limits differ between rows. The later versions had less time than the first.
- The three ideas were not tested one at a time. Switches `no-history`, `no-trust` and `no-persist` exist but were not run on this set.
- These seeds were used for tuning. Use new ones for a test.
- These games ran on an earlier one-tic version of `engine.py`. The version from request 140 replaced it, and the headline rows gave the same results on it.

## Run it

Supply your own shareware IWAD and imported recordings; neither is in this repository.

```
python -m binary.doom.route_test --iwad doom1.wad --runs run1.av.gz run2.av.gz --arm first --games 24
```

`--arm` also takes `replay`, `route`, `plain`, `plain3`, `steady3` and others listed in `route_test.py`.
