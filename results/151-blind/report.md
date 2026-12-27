# 151 · People's sketches were easier to recognize than the model's

**What was tested.** This human evaluation compared outputs of drawing baselines, including the original floating-point style learner. It did not evaluate a model that learns interchangeable parts.

**The owner recognized 35% of the original model's unpicked drawings and 57% of sketches by people.** The gap is 21.7 percentage points, exact p = 0.049. That is a detectable difference under the rule [fixed in advance](../../desk/151.md), but only just.

When the owner was willing to name an animal, they were right about as often for the model's drawings (14 of 18) as for people's (17 of 24). Most of the model's misses were drawings the owner could not identify at all.

The session was 100 cards, shuffled and blind, with one labeler. Nothing was picked for quality.

## The owner's answers

| Source | Correct | 95% interval | Can't tell | Correct when named |
|---|---:|---:|---:|---:|
| Original model | 14/40 (35%) | 22% to 50% | 22 | 14/18 |
| Human sketches | 17/30 (57%) | 39% to 73% | 6 | 17/24 |
| Model with page map | 8/30 (27%) | 14% to 44% | 19 | 8/11 |

"Can't tell" counts as a miss. The last column was not in the plan. It is a description added after seeing the results, and the owner chose which cards to name. The page map was exploratory: it did not help here, but 30 cards cannot settle a small difference.

### By animal

Correct out of cards shown, with "can't tell" in parentheses.

| Animal | Original | Human | Page map |
|---|---:|---:|---:|
| Bird | 1/4 (3) | 1/3 (2) | 0/3 (3) |
| Cat | 0/4 (2) | 2/3 (0) | 1/3 (2) |
| Dog | 0/4 (2) | 0/3 (1) | 0/3 (3) |
| Frog | 0/4 (4) | 0/3 (2) | 1/3 (2) |
| Horse | 3/4 (1) | 2/3 (0) | 0/3 (2) |
| Elephant | 0/4 (4) | 2/3 (1) | 0/3 (3) |
| Fish | 3/4 (1) | 3/3 (0) | 2/3 (1) |
| Giraffe | 3/4 (1) | 2/3 (0) | 3/3 (0) |
| Rabbit | 2/4 (2) | 2/3 (0) | 1/3 (1) |
| Butterfly | 2/4 (2) | 3/3 (0) | 0/3 (2) |

Dogs and frogs were hard whoever drew them. These counts are too small to compare animals firmly.

## The computer judge

On the same 100 cards, the [146 judge](../../binary/judge146.py) and the owner agreed on 37.

| Source | Owner correct | Judge correct |
|---|---:|---:|
| Original model | 14/40 | 21/40 |
| Human sketches | 17/30 | 17/30 |
| Model with page map | 8/30 | 20/30 |

The judge matched the owner's total on human sketches but credited many model drawings the owner could not name, especially those made with the map. Its score alone should not choose between drawing methods.

On all 800 drawings per method, the judge recognized 482 for the original, 454 with the map and 433 with the misaligned map. The map did worse than the original on 7 of 10 animals and better on 2 (p = .18).

## Overlap with training sketches

Share of drawings with a shifted ink overlap of at least 50% with some sketch of the same animal:

| Source | Training, equal-sized halves | Unused sketches, same size | All 70,000 training |
|---|---:|---:|---:|
| Original | 56.9% | 56.5% | 62.4% |
| Page map | 47.7% | 48.5% | 51.6% |
| Misaligned map | 38.2% | 39.5% | 42.4% |
| Human (30 cards) | 65.0% | 63.3% | 70.0% |

**We found little evidence of copying at the whole-picture level.** The model's drawings were about as close to sketches it had never seen as to those it learned from, and no drawing matched a training sketch exactly. With banks this large, 50% overlap is common even for human sketches, so it does not indicate copying here. This check compares whole pictures and cannot rule out copied parts, such as a single ear. That also makes the planned score that counts such drawings as misses uninformative. It is in the [summary](summary.json).

## What the drawings look like

All 800 per method, labeled and unpicked: [original](drawings-original.png) · [page map](drawings-map.png).

Two measurements made after the session, on the original model's drawings:

- **Less ink.** The model inks 16.3% of dots, against 20.1% in unused human sketches. Many drawings are unfinished.
- **Exaggerated direction.** Horizontal and vertical runs are balanced overall, as in human sketches. Within an animal, the model tends to overdo the main direction. For frogs the ratio is 1.66, against 1.30 for people.

## Limits

- One person, one session and ten animals, on 28 by 28 pictures.
- The result is close to the cutoff, so it needs other labelers before a firm claim.
- Partway through, the owner shared one card and their guess with Claude Code and said most cards were hard to tell. They were given no hint about the answer or the source, and the key stayed closed until all 100 answers were locked.

## How it was run

Prepared once at `e66e59bbca8b86b14a1b11bf369e1d3d22ea2595`, with no retries. All 34 tests passed. The original replay, the zero-mixing replay and the shared first four rows all matched exactly. The full command took 1 minute 50 seconds, with peaks of 10.9 GB of GPU memory and 2.5 GB of host memory. Versions: Python 3.12.3, PyTorch 2.6.0+cu124, NumPy 2.2.6, Pillow 13.0.0, on an RTX 4090.

The cards, answer key and individual answers stay on the training computer. [Method](../../binary/BLIND151.md)
