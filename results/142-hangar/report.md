# 142 · Can a player with a mental map finish Hangar?

**Not yet. The mapped player finished none of its 16 fresh games, while simply replaying the human's buttons finished 5.** The primary goal was not met. The map and the saved wins worked as built, but they rarely changed where the player went.

[Summary](summary.json) · [Map data](map.json) · [Request](../../requests/142-hangar.md) · [Design](../../binary/doom/HANGAR142.md)

## Fresh starts, the main test

| 16 games each | Exits | Deaths | Timeouts | Median decisions |
|---|---:|---:|---:|---:|
| **142, map and saved wins** | **0** | 13 | 3 | 1,331 |
| 141 | 0 | 14 | 2 | 1,278 |
| Replay of the human's buttons | **5** | 11 | 0 | 625 |
| Replay of the best practice winner | 0 | 14 | 2 | 691 |

- Human replay won five starts that 142 lost. The reverse never happened.
- 142 lasted longer than 141 in 9 of 16 pairs, shorter in 6, and tied once at the time limit.
- The two known loop starts and two turned starts, scored separately, gave no exits for any player.

## Why replay beat the learners

**The learned change replaced a sequence that sometimes wins.** On every fresh start 142 switched at decision 264 to a saved win that pauses for one decision at the doorway. That pause had won 3 of 14 practice starts. Replaying the same saved win here won 0 of 16. The unchanged buttons won 2 of 16 practice starts and 5 of 16 here. With counts this small, practice picked a change that did not hold up.

**The player let go of the route too easily.** This check was made after the run. After the switch, 142 lost its place on the saved path between decisions 269 and 385, with a median of 278, and began searching. In the five games replay won, its pictures also differed from the demonstration at the doorway. Their mean error over the rest of the route was 4 to 11. The player only acquires a place at error 9 or less. A game can therefore be on its way to a win while looking unfamiliar to the model.

## The map

| Over all 20 games of 142 | |
|---|---:|
| Landmarks created, per game | 461 to 3,395 |
| Position corrections from a recognized place | 47 |
| Splits by context | 0 |
| Escapes from a repeated circuit | 11 |
| Plans computed | 9,904 |
| **Decisions steered by a planned waypoint** | **0** |
| Later returns to a saved route | 1 |
| Exit approaches refused | 7 |
| Exit attempts | 0 |

- The map grew by roughly one landmark for every one to two decisions and rarely recognized an old one. With so few recognized places it can hold few usable shortcuts, which may be why no waypoint was ever followed.
- On the two known loop starts 142 did not stay in the old loops. It died at 3,649 and 1,016 decisions, where 141 timed out both times.
- [map.json](map.json) shows seed 14820001, the first fresh attempt, which ended in death. It is the player's own estimate. It was not compared with the real level.

## Practice

- The 141 stage repeated exactly, with the same checkpoint digest as the published run.
- All 12 winning practice runs were kept: 2 unchanged and 10 altered. The model's own practice added none.
- One change met the rule of wins on two different starts: the one-decision pause at step 264.
- The eight extra practice games ended in 5 deaths and 3 cuts.

Calibration passed. Replay and 142 each matched all 551 pictures and exited. 142 pressed the recorded buttons, so this earns no test credit.

## Every game

Ending and decisions, limit 5,250. The last three columns describe 142's map.

| Group | Seed | 142 | 141 | Human replay | Practice winner | Landmarks | Corrections | Escapes |
|---|---|---|---|---|---|---:|---:|---:|
| Fresh | 14820001 | death, 1,837 | death, 1,087 | death, 603 | death, 581 | 1,252 | 2 | 0 |
| Fresh | 14820002 | death, 1,051 | death, 920 | death, 625 | death, 675 | 590 | 3 | 0 |
| Fresh | 14820003 | timeout, 5,250 | death, 866 | death, 596 | timeout, 5,250 | 3,395 | 3 | 0 |
| Fresh | 14820004 | death, 962 | death, 1,314 | death, 625 | death, 1,368 | 555 | 3 | 0 |
| Fresh | 14820005 | death, 755 | timeout, 5,250 | **exit, 551** | death, 770 | 467 | 1 | 1 |
| Fresh | 14820006 | death, 4,215 | death, 1,251 | **exit, 551** | death, 1,214 | 2,795 | 6 | 0 |
| Fresh | 14820007 | death, 1,354 | death, 771 | death, 638 | death, 616 | 913 | 1 | 0 |
| Fresh | 14820008 | death, 1,011 | death, 1,637 | death, 1,429 | death, 659 | 531 | 4 | 1 |
| Fresh | 14820009 | death, 1,307 | death, 644 | **exit, 551** | death, 1,586 | 759 | 1 | 0 |
| Fresh | 14820010 | death, 1,264 | death, 1,304 | death, 937 | death, 1,202 | 816 | 1 | 0 |
| Fresh | 14820011 | death, 2,360 | death, 2,652 | death, 630 | death, 627 | 1,482 | 4 | 0 |
| Fresh | 14820012 | death, 1,100 | death, 1,040 | death, 658 | death, 589 | 613 | 1 | 1 |
| Fresh | 14820013 | death, 1,575 | death, 1,420 | death, 680 | death, 605 | 999 | 1 | 0 |
| Fresh | 14820014 | timeout, 5,250 | timeout, 5,250 | **exit, 551** | timeout, 5,250 | 3,204 | 2 | 5 |
| Fresh | 14820015 | timeout, 5,250 | death, 944 | **exit, 551** | death, 566 | 3,392 | 5 | 0 |
| Fresh | 14820016 | death, 1,262 | death, 1,390 | death, 944 | death, 706 | 804 | 3 | 1 |
| Loop | 14720007 | death, 3,649 | timeout, 5,250 | death, 688 | — | 2,310 | 2 | 2 |
| Loop | 14500001 | death, 1,016 | timeout, 5,250 | death, 664 | — | 570 | 2 | 0 |
| Turned | 14820001 | death, 1,148 | death, 712 | death, 565 | — | 753 | 1 | 0 |
| Turned | 14820002 | death, 707 | death, 1,491 | death, 1,819 | — | 461 | 1 | 0 |

There were no cuts or ambiguous endings in these 76 games.

## Run

- Code `6142cf7fcb0e5501cfb01217f291d5af0640101f`. Doom shareware 1.9, E1M1, skill 1, ViZDoom 1.3.3, NumPy 2.3.5, Python 3.12.3.
- All 117 tests passed with none skipped, including the four live checks. All 119,886 scored decisions were reproduced in the offline audit.
- Seeds were as requested. Extra practice used 14810001 to 14810008. E1M2 and 14900000 to 14900019 were not used.
- The command took 10 minutes 39 seconds on the CPU and stored 4.3 GB locally. One run, no retries.
- Checkpoint SHA-256: 142 `ce5af92ab01c372917a428abfeca1745aef9a10510094f6c7dd6d322e1c5cc8d`, 141 control `14502525fc61cbe238134abbbec5cb1c0229431f585ac42bd1d4daaad64d339e`. Both stay on the owner's machine.

## For the next design

1. **Beat human replay first.** It is the player to beat, at 5 of 16 here and 1 of 16 in 141. Start from it and depart only on strong evidence.
2. **Hold the route through unfamiliar pictures.** When the match fades, keep playing the current path for a limited time and look for it to return, before searching.
3. **Choose changes on more practice starts.** Test a candidate against unchanged replay on many new seeds before it can take over. Replays are cheap: 551 decisions each.
4. **Decide per game.** The five replay wins show some starts need no change. Practice could learn which pictures at the doorway predict that.
5. **Loosen place recognition** enough that the map closes loops, and count how often a planned waypoint is followed.

## Limits

One map, one human demonstration and 16 fresh starts. 142 had eight more practice games than 141 and several changes were tested together, so no single part can be credited or blamed. The explanations above come from traces read after the run and have not been tested.
