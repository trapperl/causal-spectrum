# 009 · Mystery Machine

**Both tests passed. The learner repaired the one changed rule on all 262,144 machines.** Gains are ± one paired block standard error.

- **Recovery at press 64 after a change:** 100% for local repair and 0% for global reset, in all 128 blocks. There was no variation between blocks, so the standard error is zero.
- **Presses to learn a new machine:** 28.53 against 47.97 for random probing, a saving of +19.446 ± 0.002. The real saving is larger, because random probing had solved only 1.1% of machines when its 48 presses ran out.

**The recovery result was close to guaranteed by the setup.** A full relearn takes about 28.5 presses. After noticing the change, global reset had about 13.5 left. This shows that local repair works within a short budget. It does not measure how much better it is when both have time to finish.

[Summary](summary.json) · [Smoke](smoke.json) · [Request](../../requests/009-mystery-machine.md) · [Design](../../binary/MACHINE.md)

## After one rule changes

Each policy faced the same 262,144 machines: 48 presses, a restart from saved memory, then one silent change and 16 more presses. Times count presses after the change and are capped at 16.

| Policy | Fully recovered | Noticed the change | Mean presses to notice | Mean presses to recover |
|---|---:|---:|---:|---:|
| Local repair | 100.00% | 100.0% | 2.50 | 7.67 |
| Global reset | 0.00% | 100.0% | 2.50 | 16.00 |
| Frozen memory | 0.00% | 100.0% | 2.50 | 16.00 |
| Random probing, local repair | 0.87% | 97.5% | 4.51 | 15.98 |

Local repair needed about 5.2 presses to fix the rule once it noticed the problem. It made exactly one wrong forecast per machine, the one that revealed the change.

| Policy | Online known / accurate | Full audit known / accurate | Never pressed known / accurate | Online wrong bits | Audit wrong bits |
|---|---:|---:|---:|---:|---:|
| Local repair | 91.9% / 98.30% | 100.0% / 100.00% | 100.0% / 100.00% | 262,144 | 0 |
| Global reset | 15.6% / 90.00% | 31.5% / 100.00% | 12.7% / 100.00% | 262,144 | 0 |
| Frozen memory | 100.0% / 93.75% | 100.0% / 93.75% | 100.0% / 93.75% | 1,048,576 | 4,194,304 |
| Random probing, local repair | 89.3% / 98.29% | 92.1% / 99.88% | 84.2% / 99.86% | 255,698 | 73,640 |

"Online" covers the 16 presses, with forecasts made before each press. "Full audit" covers all 256 responses at the end. "Never pressed" covers controls not tried at any point in the machine's history so far.

- **Frozen memory stayed confident and wrong.** It claimed to know everything and was wrong on 1 in 16 responses.
- **Global reset ended with no wrong answers in the audit,** but knew only 31.5% of the responses.
- **Random probing** missed the change on 2.5% of machines. Most of its machines were never fully learned in the first place.

## Two-press goals

After the last press, each policy gets one switch setting and a target that no single press can reach. It must use two responses it fully knows, or decline.

**After a change**

| Policy | Eligible goals | Reached | Wrong | Declined | Success |
|---|---:|---:|---:|---:|---:|
| Local repair | 262,144 | 262,144 | 0 | 0 | 100.0% |
| Global reset | 262,144 | 33,185 | 0 | 228,959 | 12.7% |
| Frozen memory | 262,144 | 141,945 | 25,765 | 94,434 | 54.1% |
| Random probing, local repair | 262,144 | 158,791 | 373 | 102,980 | 60.6% |

**Stable wiring**

| Policy | Eligible goals | Reached | Wrong | Declined | Success |
|---|---:|---:|---:|---:|---:|
| Local repair | 262,144 | 262,144 | 0 | 0 | 100.0% |
| Global reset | 262,144 | 262,144 | 0 | 0 | 100.0% |
| Frozen memory | 262,144 | 262,144 | 0 | 0 | 100.0% |
| Random probing, local repair | 262,144 | 218,377 | 0 | 43,767 | 83.3% |

Every machine had an eligible goal. After a change, local repair's success gain was +87.34 ± 0.06 points over global reset and +45.85 ± 0.09 over frozen memory.

## Stable machines

Local, global and frozen are identical here, as they should be, since nothing contradicts them. None raised a false alarm.

**First 48 presses**

| Policy | Online known / accurate | Full audit known / accurate | Never pressed known / accurate | Online wrong bits | Audit wrong bits |
|---|---:|---:|---:|---:|---:|
| Local repair | 47.7% / 100.00% | 100.0% / 100.00% | 100.0% / 100.00% | 0 | 0 |
| Global reset | 47.7% / 100.00% | 100.0% / 100.00% | 100.0% / 100.00% | 0 | 0 |
| Frozen memory | 47.7% / 100.00% | 100.0% / 100.00% | 100.0% / 100.00% | 0 | 0 |
| Random probing, local repair | 49.1% / 100.00% | 88.9% / 100.00% | 76.4% / 100.00% | 0 | 0 |

**Last 16 presses**

| Policy | Online known / accurate | Full audit known / accurate | Never pressed known / accurate | Online wrong bits | Audit wrong bits |
|---|---:|---:|---:|---:|---:|
| Local repair | 100.0% / 100.00% | 100.0% / 100.00% | 100.0% / 100.00% | 0 | 0 |
| Global reset | 100.0% / 100.00% | 100.0% / 100.00% | 100.0% / 100.00% | 0 | 0 |
| Frozen memory | 100.0% / 100.00% | 100.0% / 100.00% | 100.0% / 100.00% | 0 | 0 |
| Random probing, local repair | 92.7% / 100.00% | 95.9% / 100.00% | 88.7% / 100.00% | 0 | 0 |

The informed learner solved every machine within 48 presses. It also knew all 27,725,864 responses for controls it had never pressed, because each rule is pinned down by a few examples.

## Run

| | |
|---|---|
| Status | complete, 128 of 128 blocks |
| Code | `65c8c75c005ed042ca361aeb5b2a5cffca26534f` |
| Tests | All 30 passed, none skipped, including CUDA and the Node.js browser comparison |
| CPU and CUDA smoke comparison | 40,960 integers identical, reference digest matched |
| CPU replay after the run | Blocks 123, 42, 110 and 32, drawn at random, matched every digest and score |
| Timing block | 0.634 s, 3,229 machines per second across both histories and four policies |
| Time | 92 s from the start of smoke, 162 s estimated for the full stage |
| Peak memory | 58 MiB CUDA reserved, 1,078 MiB host |

No other study was running. The run used a separate checkout with its own lock file. The optional viewer and language model were not started. The replay ran on the same machine, so a replay elsewhere is still worthwhile.

## Limits

- **The change was easy to notice.** It reversed one rule completely, so any press of the affected button exposed it. The learner cycles through the four buttons, which is why it took 2.5 presses on average. A rule that changed for only a few switch settings would be harder to find.
- Readings had no noise, only one rule changed, and the learner's list of 70 possible rules always contained the true one.
- Local repair scored 100% on every recovery and goal measure, so this version cannot separate it from a better method. Useful harder versions would be partial changes, noisy lamps, several changes at once, or enough presses for global reset to finish.
