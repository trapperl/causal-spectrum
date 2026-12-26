# 140 · Can the player follow a demonstrated exit on Hangar?

**Not yet. The new model finished none of its six games and died in all six.** The immediate goal was not met. Its route memory worked for long stretches, though, and it no longer got stuck repeating one button.

[Summary](summary.json) · [Request](../../requests/140-hangar.md) · [Design](../../binary/doom/HANGAR140.md)

| Question | Result | Outcome |
|---|---|---|
| Does 140 finish Hangar? | 0 exits in 6 games | **Not met** |
| Do the older 139 model or fixed playback finish? | 139: 0 of 6. Playback: 1 of 6 | Playback won once |
| Does the new memory remove the stuck button? | Longest run of one action: 16 to 22 decisions, against 143 to 837 for 139 on the normal starts | **Yes** |
| Does playback reproduce the original run at its own seed? | 56 of 551 pictures identical, no exit | No, cause found below |

## Every game

Each cell gives the ending and the number of decisions. The limit was 5,250.

| Group | Seed | 140 | 139 | Fixed playback |
|---|---|---|---|---|
| Original | 14500001 | death, 1,174 | death, 1,021 | death, 664 |
| Original | 14500002 | death, 1,312 | death, 1,397 | death, 623 |
| Fresh | 14510001 | death, 2,117 | death, 1,324 | death, 672 |
| Fresh | 14510002 | death, 1,187 | death, 1,074 | death, 660 |
| Turned left | 14510001 | death, 1,025 | death, 890 | death, 643 |
| Turned right | 14510002 | death, 856 | death, 1,694 | **exit, 552** |

There were no timeouts, cuts or ambiguous endings in these 18 games. Playback's exit came after one forced right turn. It is a fixed button sequence, so it shows no feedback.

## What 140 did

| Group | Seed | First change from playback | Expected views: seen / missed | Recoveries finished | Furthest route step matched, of 551 |
|---|---|---:|---:|---:|---:|
| Original | 14500001 | 269 | 409 / 15 | 36 | 513 |
| Original | 14500002 | 271 | 663 / 44 | 26 | 547 |
| Fresh | 14510001 | 270 | 662 / 44 | 68 | 510 |
| Fresh | 14510002 | 341 | 909 / 38 | 5 | 503 |
| Turned left | 14510001 | 270 | 546 / 43 | 24 | 513 |
| Turned right | 14510002 | 270 | 611 / 36 | 12 | 544 |

- The model never tried the exit step, so no exit attempt failed. The furthest step was counted after the run from the saved traces. It is where the picture matched, which does not prove the player was standing there.
- Five of six games left the recorded buttons at decision 269 to 271. In a [separate prototype](../route-prototype/report.md) the same demonstration also broke at about 267. There, a soldier blocks a doorway in the recording but had died sooner in the live game.

## Why the calibration did not match

The recorder and the new engine set the random seed at different moments. The recorder sets it before the game opens and then starts an episode. The engine sets it again just before the episode. The two therefore get different enemy behavior from the same seed number.

This was checked after the run by replaying the 551 recorded button sets through the recorder:

| Seeding | Identical pictures | Ending |
|---|---:|---|
| As the recorder does it | **551 of 551** | **exit** |
| Set again before the episode | 56 of 551 | no exit |

The recording itself is sound. The scene first breaks clearly at decision 266. This affects only the calibration, since the three players in each test game shared one engine and seed.

## Run

- Code `bd73c74561d7a5516ecd99b49fe28fe6f3ef9792`. Doom shareware 1.9, E1M1, skill 1, ViZDoom 1.3.3, NumPy 2.3.5, Python 3.12.3.
- All 69 tests passed with none skipped, including the four live checks. Every decision in every game was reproduced in the offline audit.
- Training used one human exit of 551 decisions and 4,096 practice decisions from seed 13901001. The tree has 1,617 nodes. Smoke seed 13901000, validation seed 14001000.
- The study took 80 seconds on the CPU and stored 897 MB locally. One run, no retries. Peak memory was not measured.
- Checkpoint SHA-256: 140 `22c2477f0070b76605f46cff851e759de0898bc4a0344fa73fd639c510634612`, 139 control `5e649d1837c3847a2739cc369be5b6b03348f2b1833b5ef6fa9ba2e1dfdb5e47`. Both stay on the owner's machine.
- E1M2 and seeds 14900000 to 14900019 were not used.

## For the next design

- **Tie moves to what they answered.** The recorded buttons near decision 267 suit a doorway with a soldier in it. They need to change when he is already dead.
- **Work on survival.** All six games ended in death, after 856 to 2,117 decisions. The human took 551.
- **Learn from the model's own games.** Neither the route nor the tree changes after training.
- **Align the seeding** if the calibration should pass. Seed as the recorder does for the demonstration, or record new demonstrations with the engine's order.

## Limits

Six games per player on one map cannot separate 0 exits from 1. The route comes from one demonstration, and the escape moves and thresholds are supplied rules. The three changes were tested together, so their separate effects are unknown.
