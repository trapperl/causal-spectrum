# 152 · The model learned to repair damage, but found little to fix in its own drawings

**What was tested.** The two-pass repair used floating-point calculations on drafts from the existing picture learner. The stopping result concerns this repair procedure. It leaves the proposed shared model untested.

**The repair rule fixed 30% of the wrong dots in damaged human sketches, with gains for all ten animals. On the model's own drawings it changed only about 1.5 dots each.** That was far below the [agreed minimum](../../desk/152.md) for asking the owner to rate new cards, so the study stopped there, as designed.

No new drawings were made, seed 152001 is unused and there is no rating session. This says nothing about whether a stronger repair would help recognition.

## The two checks

Both use the surrounding rule after its second pass.

| Check | Needed | Found | Outcome |
|---|---|---|---|
| Changes old drafts enough | 8 or more dots changed on 400 of 800, and on half the drafts for 6 animals | 6 of 800, and 0 animals | Not met |
| Repairs known damage | Fewer wrong dots overall and for 6 animals | 18,033 → 12,684, and 10 animals | Met |

## Known damage

400 human sketches with artificial damage, 18,033 wrong dots at the start: 15,506 missing and 2,527 stray.

| Rule and pass | Missing ink recovered | Stray ink removed | New errors | Wrong dots left | Net fixed |
|---|---:|---:|---:|---:|---:|
| Surrounding, pass 1 | 4,545 | 1,723 | 1,131 | 12,896 | 28% |
| Surrounding, pass 2 | 4,974 | 1,727 | 1,352 | 12,684 | 30% |
| Earlier dots, pass 1 | 2,080 | 1,133 | 810 | 15,630 | 13% |
| Earlier dots, pass 2 | 2,377 | 1,206 | 1,139 | 15,589 | 14% |

The rule that sees all sides fixed a little over twice as many dots, net, as the rule that sees only earlier ones. The two also differ in how far their dots reach, so this compares these two neighborhoods and not direction alone.

## The model's own drafts

The 800 original drawings from [151](../151-blind/report.md), replayed exactly. Totals after two passes:

| Rule | Dots added | Dots erased | Drawings unchanged | Gaps closed | Drawings with a closed gap | Isolated dots removed |
|---|---:|---:|---:|---:|---:|---:|
| Surrounding | 1,155 | 66 | 276 | 2,896 of 36,974 | 501 | 66 of 74 |
| Earlier dots | 875 | 63 | 349 | 778 of 36,974 | 254 | 42 of 74 |

A gap is one to three white dots between two ink dots along a line, so many gaps are normal parts of a drawing, and one added dot can close several.

Neither rule damaged the variety of the drawings:

| Drawings | Ink | Blank | Full | Different drawings | Mean dots apart |
|---|---:|---:|---:|---:|---:|
| Drafts | 16.3% | 4 | 0 | 797 | 179.9 |
| Surrounding, pass 2 | 16.5% | 4 | 0 | 797 | 180.8 |
| Earlier dots, pass 2 | 16.4% | 4 | 0 | 797 | 180.6 |

### By animal

| Animal | Draft ink dots | Surrounding, added / erased | Earlier, added / erased | Drafts with 8+ dots changed | Wrong dots in damaged sketches |
|---|---:|---:|---:|---:|---:|
| Bird | 8,670 | 134 / 10 | 52 / 6 | 2 of 80 | 1,623 → 1,202 |
| Cat | 10,751 | 96 / 5 | 74 / 5 | 0 of 80 | 1,927 → 1,427 |
| Dog | 10,984 | 131 / 9 | 87 / 12 | 1 of 80 | 1,772 → 1,289 |
| Frog | 9,571 | 125 / 13 | 83 / 9 | 0 of 80 | 1,866 → 1,376 |
| Horse | 10,971 | 144 / 7 | 116 / 6 | 0 of 80 | 1,734 → 1,178 |
| Elephant | 10,271 | 133 / 6 | 70 / 3 | 1 of 80 | 1,863 → 1,338 |
| Fish | 8,372 | 48 / 7 | 61 / 8 | 0 of 80 | 1,632 → 1,060 |
| Giraffe | 9,415 | 89 / 0 | 130 / 2 | 0 of 80 | 1,649 → 1,067 |
| Rabbit | 11,498 | 147 / 6 | 107 / 8 | 1 of 80 | 1,928 → 1,363 |
| Butterfly | 11,791 | 108 / 3 | 95 / 4 | 1 of 80 | 2,039 → 1,384 |

The last two columns are for the surrounding rule.

## What this suggests

The model's drawings already look normal up close. Nearly every small patch resembles patches in real sketches, so a rule that sees two dots away has little reason to change anything. That fits the way the drafts are made: each dot is chosen to agree with its nearby dots. What makes a draft hard to recognize is more likely a larger problem, such as a missing side or parts that do not belong together.

This is an interpretation. The study did not test a rule with a wider view.

## How it was run

Run once at `acec52345962ffcaf33e9f65b84b755c70d1e219`, with no retries or changes. All 66 tests passed with none skipped, and the original drawings replayed exactly. The small trial completed. Its own check results do not count.

The full preparation took 42 seconds, and the whole command took 57 seconds. Peaks were 10.9 GB of GPU memory and 2.0 GB of host memory. Versions: Python 3.12.3, PyTorch 2.6.0+cu124, NumPy 2.2.6, Pillow 13.0.0, on an RTX 4090.

Counts: [development](development.json) · [receipt](receipt.json) · [method](../../binary/REPAIR152.md). Drawings, sketches and count tables stay on the training computer.
