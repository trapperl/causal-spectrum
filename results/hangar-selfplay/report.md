# Can thousands of practice games teach a better way through Hangar?

**Yes. After 42,480 practice games, the self-play champion finished 379 of 500 new games (76%). The human's original buttons finished 93 (19%).** The project owner proposed this experiment. It is separate from the numbered requests.

[Summary](summary.json) · [Self-play](../../binary/doom/selfplay.py) · [Parallel games](../../binary/doom/pool.py) · [Scoring](../../binary/doom/selfplay_final.py) · [Tests](../../binary/doom/test_selfplay.py)

| Final test, 500 new starts | Exits | Rate |
|---|---:|---:|
| Original human buttons | 93 | 18.6% |
| **Self-play champion** | **379** | **75.8%** |

The champion won 307 starts that the original lost and lost 21 that the original won. Both won 72. The test ran once, on starts never used in practice.

## What it is, and what it is not

The champion is a fixed list of buttons that survives many different enemy behaviors. **It does not look at the screen or listen.** It should not be expected to play another level. It shows how much of the difficulty on Hangar is timing, and it gives a much stronger starting route for a player that does look.

## How it learned

There are no gradients and no backprop. Plans are judged by counting wins.

1. Start from one human run of 551 decisions.
2. Make 120 changed copies with one to three small edits each, such as waiting, skipping a pause, firing, sprinting, turning or sidestepping. Some copies join two good plans.
3. Play every copy on the same 16 starts. Give the best 30 another 40 starts each, then the best 8 another 100.
4. Play the best 3 against the current champion on 200 starts not used to pick them. The highest score becomes champion, and ties keep the old one.
5. Repeat from the new champion. Practice starts are never reused.

| Round | Games so far | Champion, of 200 | Best challenger, of 200 | Replaced |
|---:|---:|---:|---:|---|
| 1 | 4,720 | 34 | 90 | Yes |
| 2 | 9,440 | 89 | 90 | Yes |
| 3 | 14,160 | 97 | 89 | No |
| 4 | 18,880 | 88 | 118 | Yes |
| 5 | 23,600 | 116 | 120 | Yes |
| 6 | 28,320 | 115 | 115 | No |
| 7 | 33,040 | 127 | 140 | Yes |
| 8 | 37,760 | 132 | 143 | Yes |
| 9 | 42,480 | 136 | 147 | Yes |

The challenger column is the best of three, so it runs a little high. The final test above is the fair number. The rate rose most in rounds 1 and 4.

## What practice showed

- **The original buttons win about 18% of the time.** They won 182 of 1,000 practice starts. Earlier tests of 16 to 24 games gave 1, 5 and 2 wins, a spread that comes from small samples.
- **Losing means getting knocked off the route.** None of those 1,000 games ended in a death before the buttons ran out. The player was alive but not at the exit. The same was true of every loss in the final test.
- **The champion mostly keeps moving.** It adds a small turn at the start, sprints through one stretch, fires during two pauses, and advances and sidesteps near the end where the original stopped to shoot. It is 544 decisions long.

## Run

- Doom shareware 1.9, E1M1, skill 1, ViZDoom 1.3.3, four tics per decision.
- Practice took 26 minutes with 22 games at a time on the CPU, sharing the computer with experiment 143. The final test took 49 seconds with 28 at a time.
- Practice holds each decision for four tics in one call, which is about twice as fast. On the 16 fresh starts of experiment 142 it gave the same five replay wins as the one-tic engine. The final test used the one-tic engine.
- Starts: baseline 15100001 to 15101000, practice from 15110000, final 15300001 to 15300500. E1M2 and 14900000 to 14900019 were not used.
- These final games were not recorded, so there is no offline picture audit. The engine confirmed the executed buttons on every decision.
- The published code checks finalists on 400 starts. The run above used 200. The button lists, recordings and game files stay on the owner's machine.

## For the next design

1. **Use this champion as the default route** in the 143 player in place of the original human run.
2. **Give it eyes.** These games can supply thousands of labeled examples of being on or off the route. Learn which picture predicts a loss, then practice corrections from exactly those points.
3. **Keep test sets large.** Hundreds of games now cost less than a minute.

## Limits

One map, one difficulty and one starting demonstration. The set of possible edits was chosen by hand. One practice run was made, so how much results vary between runs is unknown.
