# 162 · Can a learner discover the parts it can safely swap?

**Pass, on every world.** The owner's exact swap rule found every hidden part and every truly interchangeable setting from recordings alone. It kept every near match apart, merged nothing where nothing was interchangeable, and answered "unknown" where the deciding evidence was missing. No unsafe swap or invented evidence appeared at any recording length.

**This was the expected outcome.** The proofs in the [design](../../desk/162.md) make a pass nearly certain if the code is right. It shows the rule working from start to finish on artificial data that keeps the design's promises. It is **not** evidence that photographs, language or other natural recordings contain such parts.

## Result

32 new private worlds at each size, four paired views per world, 24,576 records per view.

| View | Required | 128 switches | 512 switches | Gate |
|---|---|---:|---:|---|
| A · exact | Find all parts and merge all safe pairs | 32/32 | 32/32 | pass (31) |
| B · almost | Keep apart settings that agree in 63 of 64 contexts on an indicator | 32/32 | 32/32 | pass (31) |
| C · none | Merge nothing | 32/32 | 32/32 | pass (32) |
| D · missing | Say unknown for the two undecidable pairs, and settle the rest | 32/32 | 32/32 | pass (32) |

All 64 worlds passed all four views, so there is no failure category to report.

| Count at full length | 128 | 512 |
|---|---:|---:|
| Parts found in A, isolated + cycle | 512 + 512, all | 2,048 + 2,048, all |
| Safe pairs certified in A | 8,192, all | 32,768, all |
| Near matches kept apart in B | 1,024, all | 4,096, all |
| Setting pairs examined in C, none merged | 147,341,312 | 589,365,248 |
| Undecidable pairs left unknown in D | 64, all | 64, all |
| Missing cells refused by the model in D | 32, all | 32, all |

Every spelling was recovered exactly. In A and B, 512 fresh scenes per world stayed correct after all eligible parts were swapped at once, and the swaps reversed exactly.

## What the swap rule contributed, and what it did not

- **Credit to the rule:** finding the part boundaries, merging exactly, keeping the near matches apart and withholding judgment. In half the parts, the two ends of an indicator have identical wiring, so wiring alone cannot separate them.
- **No credit for finding the wires.** Simple change frequency tied on every scope at full length, and it was **ahead on short recordings**. The nine-record certificate adds proof. It does not find wires sooner.
- **Given correct wires, both routes reach identical answers.** The frequency control passes its wires to the same swap-rule search. This run did not include a rival method for finding parts that starts from raw recordings.

## Controls

| Control | Result |
|---|---|
| Wiring lists only, true scopes | Merged both ends on all 1,280 isolated edges per view. Exact on the cycle. |
| True parts, shuffled roles | A: 38,245 unsafe swaps and as many safe pairs missed, of 40,960. B: 33,772 of each, of 35,840. |
| Allow one exception, true parts | Wrongly merged all 5,120 near matches in B |
| Missing means agreement, true parts | Wrong on all 128 undecidable pairs in D in one of the two compatible worlds |
| Single-switch rates | 0 of 128 scopes in every view |
| Two-switch rates | 0 of 128 scopes in A, B and D. **98 of 128 in C**, where the last mode exposes extra information, as the design allowed. |
| Raw lookup, true scopes | Every observed cell correct. It predicts perfectly and discovers no parts. |

## Short recordings

Descriptive only. Same worlds, using just the first records of each tape. View A is shown, and B and D behave alike. Parts are withheld until every scope in the world is proven.

| Records | Size | Scopes proven | Scopes right by frequency | Parts reported | Pairs called same / unknown |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 128 | 767 of 768 | 768 | 0 of 1,024 | 0 / 0 |
| 2,048 | 128 | 768 | 768 | 0 | 0 / 0 |
| 4,096 | 128 | 768 | 768 | 889 | 2,319 / 4,793 |
| 8,192 | 128 | 768 | 768 | 1,024 | 8,106 / 86 |
| 24,576 | 128 | 768 | 768 | 1,024 | 8,192 / 0 |
| 1,024 | 512 | 0 of 3,072 | 2,863 | 0 of 4,096 | 0 / 0 |
| 2,048 | 512 | 2,153 | 3,072 | 0 | 0 / 0 |
| 4,096 | 512 | 3,072 | 3,072 | 1,893 | 2,952 / 12,192 |
| 8,192 | 512 | 3,072 | 3,072 | 4,096 | 31,487 / 1,281 |
| 24,576 | 512 | 3,072 | 3,072 | 4,096 | 32,768 / 0 |

With less evidence the rule claimed less and said unknown more. **It never made an unsafe swap** in any of the 1,280 checks (64 worlds, four views, five lengths). In C it merged nothing at any length. At 512 switches and 1,024 records, frequency's guessed wires contradicted the recording in 31 of 32 worlds in A.

## A worked separator

From the [public toy](../../binary/SWAP162.md#public-toy-for-the-report), not a scored world. Red settings 0 and 3 agree in all 64 combinations of mode and blue setting, so they merge. Change one reading, at mode 3 with blue setting 0, from 0 to 1 for red 0. Red 3 still gives 0 there. The other 63 combinations agree, and that single one keeps them apart. Hide that reading and both worlds fit the recording, so the right answer is unknown.

## Size

| Bytes per world, average | 128 | 512 |
|---|---:|---:|
| Raw tables | 24,966 | 99,846 |
| Model, A | 8,222 (33%) | 32,870 (33%) |
| Model, B | 9,918 (40%) | 39,654 (40%) |
| Model, C | 24,966 (100%) | 99,846 (100%) |
| Model, D | 8,298 (33%) | 32,946 (33%) |
| Evidence packet, A | 223,956 | 895,764 |

The tables shrink. The evidence is far larger than the model, and keeping a scene's exact spelling needs an extra byte per part.

## Run record

- Ran once at `f1c020225e95746b2de1a551fc45b6dcd5b5fd58` with no deviations. The public tests, the private pilot and the timing gate passed before any scored key was drawn.
- 228 s in total, 213 s of it scored. One CPU thread. At most 248 MiB of memory and 1.3 MB of local files. Python 3.12.3, g++ 13.3.0. Integers only, no gradients.
- At full length, summed over all worlds, the learner made 17.2 million support offers and 37.7 million frame projections in A at 128 switches, and 18.4 million and 151.0 million at 512. It evaluated 165,888 and 663,552 masks.
- **Before the run** I read all of the code. I also ran it in a scratch folder on ten throwaway worlds with public-style keys outside the pilot and scored ranges, plus the public tests with memory checks. Nothing was changed afterwards. Those worlds are not counted here.
- Seeds, recordings, individual worlds and witnesses stay private. [Aggregates](summary.json).
