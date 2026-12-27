# Can thousands of practice games teach a better way through Hangar?

**Training and playback.** The [trainer](../../binary/doom/selfplay.py) used floating-point random choices for route edits and parent selection, integer win counts and no backpropagation. The champion replayed a fixed button sequence without sight or sound. These results measure route optimization on Hangar.

**Yes. After 158,400 practice games, the self-play champion finished 490 of 500 new games (98%). The human's original buttons finished 95 (19%).** The project owner proposed this experiment. It is separate from the numbered requests.

Practice ran in two legs. Each champion had its own final test on 500 starts never used before.

| Final test | Original buttons | First champion | Second champion |
|---|---:|---:|---:|
| After 42,480 games | 93 of 500 | 379 of 500 | not made yet |
| **After 158,400 games** | 95 of 500 | 361 of 500 | **490 of 500** |

## Second leg

The second leg continued from the first champion for 115,920 more games in 40 minutes, using the same method with 400 finalist starts per round and up to 28 games at a time.

- The second champion won 138 starts that the first lost and lost 9 that the first won. A 95% interval for its exit rate is 96.4% to 98.9%.
- In all ten misses the player was alive but had not exited when the buttons ran out. The plan is 538 decisions long.
- The first champion scored 76% in its own test and 72% here. That is ordinary variation between sets of starts.
- **It is still a fixed list of buttons and does not see or hear.** It was trained and tested only on E1M1 at skill 1.
- With ten misses in 500, this setting leaves little room to show the value of looking. A higher skill or an unseen level would be a more useful test of a player that reacts.
- Practice starts ran from 15120000 and the final test used 15310001 to 15310500. Details are in [second-leg.json](second-leg.json).

| Round | Games in this leg | Champion, of 400 | Best challenger, of 400 | Replaced |
|---:|---:|---:|---:|---|
| 1 | 5,520 | 294 | 333 | Yes |
| 2 | 11,040 | 333 | 336 | Yes |
| 3 | 16,560 | 353 | 364 | Yes |
| 4 | 22,080 | 354 | 356 | Yes |
| 5 | 27,600 | 345 | 360 | Yes |
| 6 | 33,120 | 357 | 368 | Yes |
| 7 | 38,640 | 353 | 376 | Yes |
| 8 | 44,160 | 365 | 373 | Yes |
| 9 | 49,680 | 364 | 372 | Yes |
| 10 | 55,200 | 369 | 372 | Yes |
| 11 | 60,720 | 369 | 371 | Yes |
| 12 | 66,240 | 368 | 373 | Yes |
| 13 | 71,760 | 368 | 367 | No |
| 14 | 77,280 | 368 | 376 | Yes |
| 15 | 82,800 | 374 | 378 | Yes |
| 16 | 88,320 | 368 | 383 | Yes |
| 17 | 93,840 | 383 | 384 | Yes |
| 18 | 99,360 | 386 | 386 | No |
| 19 | 104,880 | 381 | 386 | Yes |
| 20 | 110,400 | 383 | 389 | Yes |
| 21 | 115,920 | 385 | 390 | Yes |

# First leg

Everything below describes the first champion, which experiment 144 builds on.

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

One map, one difficulty and one starting demonstration. The set of possible edits was chosen by hand. Both legs form a single line of practice, so how much results vary between separate runs is unknown.
