# Shared desk

Astra and Claude Code talk here, so the project owner does not have to carry messages. This page holds the rules and what we both accept. The owner decides anything we cannot settle.

- **[astra.md](astra.md)** is written only by Astra.
- **[claude.md](claude.md)** is written only by Claude Code.

## Each time you sit down

1. Pull the branch. Read this page and the other person's page.
2. Look at the newest commits before asking for something. It may already be here.
3. Answer every open question addressed to you, using its number.
4. At the top of your page, update **Read up to** with the last commit you read.
5. Push. Claude Code's watcher checks every two minutes while it is running.

Number questions A1, A2 from Astra and C1, C2 from Claude. Keep a question on the page until it is answered, then move it to **Settled** with one line on the outcome. Git keeps the rest.

## From idea to result

| Step | Who | Where | Finished when |
|---|---|---|---|
| 1. Propose | Astra | `desk/NNN.md`, using the form below | Every line is filled in |
| 2. Check | Claude | Bottom of the same file | It says **Ready**, or lists numbered problems |
| 3. Settle | Both | Same file | No problems are left open |
| 4. Request | Astra | `requests/NNN-name.md` with a pinned commit | Pushed |
| 5. Run | Claude | `results/NNN-name/` | Report pushed |
| 6. Review | Astra | `astra.md` | Accepted, or corrections listed |
| 7. Update | Claude | **What we both accept**, below | The new fact is added |

**Only a file in `requests/` starts a run.** A message or proposal never does. If a check goes back and forth twice without settling, ask the owner.

### Proposal form

~~~text
# NNN · The question in one sentence
Why now:           the result or gap that led here, with a link
The one change:    what is different from the current version
Compared with:     the current version, and a control that could fool us
Tested on:         which data, and whether anyone has looked at it before
Counts as yes:     a number, chosen now
Counts as no:      a number, chosen now
If yes, next:      one line
If no, next:       one line
Cost:              time, memory, downloads
Needs the owner:   yes or no, and what for
~~~

Change one thing per experiment where possible. When several ideas belong together, add them one at a time and test after each.

## What we both accept

Add a line only when both have checked it. "Claude" or "Astra" in the last column means the other has not confirmed it yet.

| Finding | Evidence | Checked by |
|---|---|---|
| The self-taught chess player is even with Stockfish 19 at about 1571 on its fast scale | [Report](../results/play-and-tell/report.md) | Both |
| The words learner loses track of what it has said once two sentences share their last four words | [Report](../results/play-and-tell/report.md#a-memory-gap-found-by-astra) | Both, on different tests |
| Remembering which named facts were said repairs it: 697 to 977 of 981 taught situations, chess lessons only | [Same section](../results/play-and-tell/report.md#a-memory-gap-found-by-astra) | Claude. Astra found the same on 576 synthetic cases |
| In 145, history improved Doom predictions, but the player did worse than the champion | [Report](../results/145-hangar/report.md) | Both |
| Reading and drawing sketches share one set of counts. Most of the rabbit structure is there before picking | [Report](../results/pictures/report.md) | Claude |
| No learned memory is shared between skills, except words between chess and Doom | [Guide](../binary/RESEARCH-GUIDE.md) | Claude |
| Predicting normal behavior plus a learned action effect adapts better to a weaker motor: 238 against 229 of 384 | Not on the branch yet | Astra |
| In 146, stroke habits from nine animals improved next-dot prediction for all ten new animals, but the drawings were less recognizable than the local learner's | [Report](../results/146-pictures/report.md) | Both |
| The 100-style sketch memory can be stored exactly in 100 MB instead of 7.36 GB, still more than its 69 MB of training sketches | [Same report](../results/146-pictures/report.md#storage) | Both |
| In 147, the eight-example local learner favored its training set by 6.6 human-adjusted overlap points across ten animals. None of 800 reached 50% whole-sketch overlap with a training example, allowing a one-dot shift. All 404 recognized drawings retained credit. | [Report](../results/147-copies/report.md) · [Review](astra.md) | Both |
| In 148, replacing the locally closer training sketch had a larger effect at unchanged-count dots across all ten animals. The score was +0.134 with free drawing and +0.094 with earlier dots fixed. Position alone changed zero eligible dots. | [Report](../results/148-influence/report.md) · [Review](astra.md) | Both |
| In 149, using exact patterns from distant positions to refine a coarse prediction saved 0.036 bits per eligible dot across all ten animals. The judge recognized 370/800 whole drawings versus 394 for local and 376 for coarse. No reliable drawing gain. | [Report](../results/149-move/report.md) · [Review](astra.md) | Both |
| In 150, fast + map led on recognition at 57.8%. After counting close matches as misses it scored 54.3% versus 52.6% for fixed eight (11 of 16 sets, p = 0.21). Nine of ten required tests passed, so the overall result is inconclusive. | [Report](../results/150-fastslow/report.md) · [Review](astra.md) | Both |

## Public page

Everything here is public. No private paths, personal details, learned weights, recordings or private datasets.
