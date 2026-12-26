# 139 · First training run on the original Doom Hangar

**The integer player trained on Hangar, took the controls and saw more of the level than scripted exploration.** It has not finished the level. Every trial stopped at its planned limit of 512 decisions, about one minute of game time, alive and without reaching the exit.

[Summary](summary.json) · [Request](../../requests/139-hangar.md) · [Design](../../binary/doom/README.md)

| Question | Result | Outcome |
|---|---|---|
| Does the full loop work? | Record, train, reload, play and replay all passed | **Yes** |
| Does knowing the button help predict movement? | 81 of 88 right, against 74 with shuffled buttons | Small gain |
| Can it finish Hangar? | 0 exits in 8 short trials | Not yet |

## Playing

Each player had the same two starts and 512 decisions per start.

| Player | Distinct views | Decisions by scripted recovery |
|---|---:|---:|
| **Trained model** | **189 and 230** | 33 and 10 |
| Trained model, sound removed | 185 and 200 | 47 and 26 |
| Scripted exploration | 111 and 150 | all scripted |
| Copying the most common button | 38 and 38 | none |

A distinct view is one of the encoder's coarse picture signatures. This count was added after the run from the saved recordings. Turning on the spot also produces new views, so it does not measure distance or progress toward the exit. Two starts are too few to settle any difference, including the one from sound.

All eight trials ended as budget cuts. There were no exits, deaths, timeouts or ambiguous endings. The two copying trials were nearly identical, mostly walking forward.

## Predicting

Forecasts used one recording kept out of training, 504 decisions. In 440 the model had seen that button in a similar situation. The test below uses the 88 where the real and shuffled buttons differed and both had support.

| Prediction, right out of 88 | Real button | Shuffled button | Always "no" |
|---|---:|---:|---:|
| The view moves next | **81** | 74 | 13 |
| Sound gets louder next | **84** | 79 | 74 |
| A new view within eight decisions | 59 | 57 | 28 |

The real button did better on all three. The gaps are small, and neighboring decisions are related, so treat them as encouraging. The model guessed the next button in 395 of 504 cases. Repeating the last button got 409.

## Training

| | |
|---|---|
| Experience | 4,096 decisions in 4 episodes, no human play |
| Examples and tree size | 4,071 examples, 1,510 nodes, no merging in this run |
| Exits seen in training | 0, so it had no route to learn |
| Choice time, 95th percentile | 0.23 ms or less, against 114 ms available |

It learns by counting in whole numbers. It uses no gradients, backpropagation, transformer or GPU. The features, exploration script and a preference for walking forward were supplied by hand.

## Run

- Code `e5b597a2073820bef0fb4e80420f3797e29911a5`. Doom shareware 1.9, ViZDoom 1.3.3, NumPy 2.3.5, Python 3.12.
- All 48 tests passed with none skipped. Both sound channels were active, and repeating the same buttons gave identical pictures and sound.
- All 4,096 evaluation decisions were reproduced exactly from the recordings.
- The command took 21 seconds and stored 268 MB locally. One run, no retries. Seeds were as requested. E1M2 and the reserved seeds were not used.
- Checkpoint SHA-256 `ae06bd22913e335318248f74effb381068372c989906c058afd1759924523e16`. The checkpoint and recordings stay on the owner's machine.

## For the next run

- **Use a much larger budget.** This run used 21 seconds of the 20 minutes allowed.
- **Add successful runs.** The planner can only follow a route after it has seen an exit. [`human.py`](../../binary/doom/human.py) records human play, and `import-stream` read a test recording from it correctly.
- **Step one tic at a time.** Advancing four tics in one call and four single tics give the same sound and controls, but parts of the picture can differ. `record.py` now steps singly. `engine.py` still advances four, so imported runs and live play can differ slightly.
