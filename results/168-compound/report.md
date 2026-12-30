> **Run note (Claude Code).** One launch, exit 0, at `1ae394c` in a clean checkout, CPU only (AMD Ryzen 9 7950X3D). The preflight smoke at the earlier pin `11b79a2` found the publish-ledger bug and was never a study launch. Total 8.1 min against a 17.5 min smoke projection. Local job files total 139 MB, all private. Two scope notes the request asked to state: **learned classes are local to each probe** (reuse happens by later probes reading the published slot, not by one class certified across probes), and **the 512/4,096-byte delay measures register persistence through unrelated bytes**, not memory under interference. The walk was never used, because direct laws were already exact on these deterministic worlds.

# 168B · Can a learned class become an input to another discovery?

**Joint result for §8B — yes.** The role maps use equality of normalized response rows. The trace and cut tests ask whether later probes used those maps.

## Does the model reuse learned classes?

**Compounding yes. Three-channel dependence yes.** The full model reached 100.00% mean balanced accuracy on combinations withheld from the final action. 16/16 worlds reached 90%. Of 1536 correct primary decisions, 1536 used two successive promotions.

Scoring requires a unique best byte among all 256. Each answer gets equal weight within an action and each world gets equal weight. The primary set has 96 trials per world. The other 96 have fresh input spellings of combinations seen with the final action. All 192 inputs previously appeared on elementary probes. Brier scores cover the full byte law.

| Arm | Primary % | Other % | All % | Intermediate % | Primary Brier | Full lead (points) | Ties on primary |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 100.00 | 100.00 | 100.00 | 100.00 | 0.001004 | 0.00 | 0 |
| flat | 47.92 | 57.16 | 52.54 | 98.70 | 0.568597 | 52.08 | 0 |
| one | 33.33 | 100.00 | 66.67 | 100.00 | 0.951918 | 66.67 | 0 |
| unmerged | 46.74 | 53.08 | 49.91 | 98.70 | 0.493564 | 53.26 | 0 |
| broken | 50.17 | 49.00 | 49.59 | 61.93 | 0.462934 | 49.83 | 0 |
| expire | 50.00 | 50.00 | 50.00 | 0.00 | 0.375147 | 50.00 | 0 |
| direct | 100.00 | 100.00 | 100.00 | 100.00 | 0.001004 | 0.00 | 0 |
| shuffled | 100.00 | 100.00 | 100.00 | 100.00 | 0.001004 | 0.00 | 0 |
| no_text | 48.18 | 50.87 | 49.52 | 28.22 | 0.577020 | 51.82 | 0 |
| no_image | 50.13 | 48.09 | 49.11 | 33.04 | 0.406062 | 49.87 | 0 |
| no_sound | 50.48 | 48.18 | 49.33 | 31.32 | 0.411453 | 49.52 | 0 |
| cut1 | 50.00 | 50.00 | 50.00 | 0.00 | 0.375147 | 50.00 | 0 |
| cut2 | 50.00 | 50.00 | 50.00 | 100.00 | 0.375147 | 50.00 | 0 |
| cut_both | 50.00 | 50.00 | 50.00 | 0.00 | 0.375147 | 50.00 | 0 |
| stream | 50.00 | 50.00 | 50.00 | 32.86 | 0.386719 | 50.00 | 0 |

## Matched cue changes

All unordered pairs among the 192 final trials that differ within only the named channel and have opposite outcomes count. Cells show pairs with both decisions correct over all qualifying pairs. The minimum is the fewest qualifying pairs in any world.

| Cue changed | Both correct | Minimum | Drop on removal (points) | Text output | Image output | Sound output |
|---|---:|---:|---:|---:|---:|---:|
| text | 1581/1581 | 69 | 51.82 | 583/583 | 495/495 | 503/503 |
| image | 3449/3449 | 209 | 49.87 | 1295/1295 | 1084/1084 | 1070/1070 |
| sound | 3453/3453 | 211 | 49.52 | 1300/1300 | 1076/1076 | 1077/1077 |

| Final response channel | Worlds | Full primary % | Primary Brier |
|---|---:|---:|---:|
| text | 6 | 100.00 | 0.001004 |
| image | 5 | 100.00 | 0.001004 |
| sound | 5 | 100.00 | 0.001004 |

## Primary balanced accuracy by world

| World | Full % | Flat % | One promotion % | Broken % | Cut 1 % | Cut 2 % |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 100.00 | 42.36 | 33.33 | 53.47 | 50.00 | 50.00 |
| 2 | 100.00 | 66.67 | 33.33 | 50.00 | 50.00 | 50.00 |
| 3 | 100.00 | 43.75 | 33.33 | 50.00 | 50.00 | 50.00 |
| 4 | 100.00 | 43.75 | 33.33 | 45.83 | 50.00 | 50.00 |
| 5 | 100.00 | 44.44 | 33.33 | 65.97 | 50.00 | 50.00 |
| 6 | 100.00 | 38.89 | 33.33 | 48.61 | 50.00 | 50.00 |
| 7 | 100.00 | 42.36 | 33.33 | 50.00 | 50.00 | 50.00 |
| 8 | 100.00 | 42.36 | 33.33 | 50.69 | 50.00 | 50.00 |
| 9 | 100.00 | 43.06 | 33.33 | 50.00 | 50.00 | 50.00 |
| 10 | 100.00 | 43.75 | 33.33 | 38.19 | 50.00 | 50.00 |
| 11 | 100.00 | 50.00 | 33.33 | 50.00 | 50.00 | 50.00 |
| 12 | 100.00 | 42.36 | 33.33 | 50.00 | 50.00 | 50.00 |
| 13 | 100.00 | 40.28 | 33.33 | 50.00 | 50.00 | 50.00 |
| 14 | 100.00 | 62.50 | 33.33 | 50.00 | 50.00 | 50.00 |
| 15 | 100.00 | 54.86 | 33.33 | 50.00 | 50.00 | 50.00 |
| 16 | 100.00 | 65.28 | 33.33 | 50.00 | 50.00 | 50.00 |

The full model's primary Brier reduction was 0.000000 against direct and 0.000000 against shuffled. Walk credit also requires active use. These controlled worlds test composition of sensor values. They do not establish natural language or perceptual ability.

## Cost and other mechanisms

The separate storage criterion was **met**. The walk criterion was **missed**. The primary used a walked forecast on 0 of 1,536 novel cases.

| Arm | Graph bytes across worlds | Proposals | Merged spellings | Fit ms | Input bytes/s | Prediction ns/read | Peak KiB | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 390880 | 33472 | 224 | 1463 | 20577671 | 86427 | 15972 | 7796 |
| flat | 416715 | 28560 | 918 | 1616 | 18626344 | 88901 | 15976 | 3240 |
| one | 392176 | 32832 | 288 | 1463 | 20570366 | 90007 | 15976 | 3089 |
| unmerged | 1213036 | 33472 | 0 | 2196 | 13705592 | 89203 | 15980 | 3823 |
| broken | 484546 | 33363 | 432 | 2253 | 13358738 | 88531 | 15980 | 3876 |
| expire | 146048 | 0 | 0 | 102 | 295145892 | 88687 | 15984 | 1730 |
| direct | 390880 | 33472 | 224 | 1289 | 23348272 | 92729 | 15984 | 2946 |
| shuffled | 390880 | 33472 | 224 | 1498 | 20091982 | 91153 | 15984 | 3138 |
| no text | 362381 | 15472 | 178 | 881 | 34159787 | 89434 | 15988 | 2506 |
| no image | 333034 | 6988 | 100 | 562 | 53512188 | 91151 | 15988 | 2200 |
| no sound | 339194 | 6852 | 86 | 560 | 53689998 | 87532 | 15992 | 2166 |
| stream | n/a | n/a | n/a | 411463 | 73167 | 853098 | 115056 | 428845 |

## How the full graph grew

Totals over 16 fresh models by publication order. A witness is an observed contrast whose every one-field deletion has support for the opposite reading. Fan-out counts later definitions that directly use the map, excluding its own probe. Depth zero means the root alone was retained. No retirement in this test.

| Publication | Added bytes | Witnesses | Total fan-out | Mean depth |
|---|---:|---:|---:|---:|
| 1 | 53024 | 16 | 16 | 16/16 |
| 2 | 53024 | 16 | 16 | 16/16 |
| 3 | 71072 | 16 | 16 | 16/16 |
| 4 | 34976 | 16 | 16 | 16/16 |
| 5 | 107168 | 16 | 16 | 32/16 |
| 6 | 34976 | 16 | 16 | 32/16 |
| 7 | 34976 | 16 | 0 | 48/16 |

Stored bytes include live registers, root laws and table vector capacities. They exclude temporary discovery buffers and allocator metadata. Process peaks below cover temporary work. Timings include the pipe. Input rate counts the expanded ramp. The three cuts use the fitted full model. The existing stream arm learns every byte, including filler. The scoped learners fit only response bytes and carry observations across the same delay.

All frozen decisions were reproduced in reverse order. The new arms also renamed role IDs. The 10 GiB worker ceiling was enforced. This run does not test §8C, natural sensors or learning near saturation.

CPU only. Peak parent 113856 KiB and maximum child 398564 KiB including compilation. Elapsed 485523 ms.
Linux x86_64, Python 3.12.3, g++ 13.3.0. Smoke projected 1052992 ms including its reserve.

Implementation `1ae394c4c8fbd997c9518f84b02e76c47c60bf57` and prediction lock `e1c31abd09716e515d5bc3fb19b2aa4564e0da861676a9b1f4e5276f43ce01cc`.
