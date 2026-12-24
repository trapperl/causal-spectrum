# 125 · Picking a witness before planning

**Passed.** On 24 fresh worlds with a hidden alignment, the learner chose two extra boards before seeing either answer. All 24 maps were exact. The same log planner reached 24 of 24 goals, compared with one after shuffling the same grains. The benefit came from how the model collected evidence. No planner weights changed.

[Protocol](protocol.md) · [Frozen code and pilot](https://github.com/trapperl/causal-spectrum/commit/afdd80b43e4e2c5be03ee86a9bb27423132fc955) · [Score](summary.json) · [Independent checks](replay.json)

## What the model had to discover

Two commands move grains across a 48 × 48 board. The direction at each site depends on a hidden material. The model can measure possible directions for each command, yet still be unsure which directions belong to the same material. In 12 primary worlds the source pairing transferred. In 12 it changed. The model never received this distinction. The [twin test](../../binary/test_layout125.py) shows how opposite pairings can give byte-identical calibration evidence.

There were 1,271 to 1,422 sites with independent binary choices. For each of the two surviving alignments, the learner verified one completion against graph 110. It also verified that either choice at each free site pointed into an occupied calibration cell, so changing that choice could not have altered any observation. A special additional site, the witness, was pinned under one command and had a different required direction under the other for each alignment.

With F such free sites, there are exactly 2^(F+1) compatible maps in this model class. One grain can reveal at most one binary choice. Every free origin must be tested, since changing an untested route cannot affect another grain. A single board testing them all would block both possible landings of at least one free grain under either command. These checks establish lower bounds of F+1 placements and two boards, conditional on complete displacement sets, a shared partition, arbitrary target assignments, a correct deterministic graph and noiseless resets. The [original proof](../124-guard/alignment.md) spells out the assumptions.

The [learner](../../binary/probe125.py) picked a witness and separated the candidate landing cells with alternating bands. It checked disjointness and visibility explicitly before ordering either response. The same decoder processed designed, fixed and shuffled boards. With at most two possible senders per empty site, a single arrival gives an odd sum of choices and no arrival gives an even sum. Observed departures add restrictions. Solving those binary equations for each alignment gives all forced links. The point map for planning is the compatible completion closest to the frozen guess. A guess never earns a certificate.

## Fresh score

The 24 primary worlds used 624 calibration boards with 411,662 grains in total. All three additional schedules used exactly the same origins, commands, individual panel sizes and decoder. The frozen procedure chose no additional board.

| Observation procedure | Extra boards | Extra grains | Wrong links of 110,592 | Unresolved links | Exact 32-step paths of 48 | Log goals of 24 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen 119 | 0 | 0 | 34,119 | 110,592 | 0 | 0 |
| Fixed row order | 48 | 32,142 | 14,278 | 30,174 | 0 | 0 |
| Shuffled | 48 | 32,142 | 4,968 | 10,374 | 0 | 1 |
| Designed | 48 | 32,142 | 0 | 0 | 48 | 24 |

All three two-board schedules identified the global alignment in every primary world. Only the designed schedule resolved every remaining local choice. All 24 lower bounds were attained. The gain in exact paths was 1.0 over each comparator. The gain in log goals was 23/24 over shuffling with paired standard error 1/24, and 1.0 over both other comparators. All six gains cleared the predeclared two-standard-error threshold across worlds. No adjustment was made for multiple comparisons.

Log and the protected 122, 123 and 124 planners each solved 24/24 after design. When log already forecasts a hit, the retry is skipped. With shuffling the corresponding goal counts were 1, 2, 1 and 1. A lucky realized goal can still have an incorrect forecast. Every selected endpoint forecast on the shuffled primary worlds was wrong.

### A changed pairing, cell by cell

![The same 1,404 placements using row order, shuffling and planned stripes, followed by the remaining uncertain origins in orange.](boards.svg)

World 22500001 is the first changed-pairing case. Each top panel overlays two separate boards, with the same witness circled. The lower row marks unresolved origins in orange. Some guesses there happened to be correct. A site can have two uncertain links, so the number of wrong links and the number of unresolved sites differ. The [figure generator](../../binary/plot125.py) checks every panel response and route digest against the scored record.

## Where the proof stops

| Control group | Worlds | Additional boards | Exact maps | Exact paths | Log goals |
|---|---:|---:|---:|---:|---:|
| Unique alignment | 12 | 0 | 12 | 24 | 11 |
| No separating witness | 12 | 0 | 0 | 0 | 0 |
| Different displacement pairs | 12 | 0 | 0 | 0 | 0 |

Across all 60 worlds the method certified 36 maps, recovered 72/120 paths exactly and reached 35/60 goals. No arm certified an incorrect link. In world 22500002 the map and forecast were exact but search missed the goal. In all 24 stress worlds the full map remained provisional. An inability to certify these layouts leaves open what a different intervention could learn. These engineered families test the stated conditions. Their frequencies do not estimate how often those conditions occur in ordinary worlds.

## Verification

The [pilot](pilot.json) missed the planning threshold over shuffling. The final decision rule was frozen before scoring. The CPU runner regenerated the full score. A [separate replay](../../binary/replay125.py) used the hidden answers only after scoring, reconstructed 72 purchased maps by counting connected groups of possible flips, replayed 480 path evaluations and checked 960 selected words against a flat sender-count implementation. The primary run took 29.2 seconds of wall time here with four workers, excluding replay. This timing does not measure full worker memory or comparable device performance.

~~~sh
OPENBLAS_NUM_THREADS=1 python binary/scope_run.py results/125-witness --pilot --audit
OPENBLAS_NUM_THREADS=1 python binary/scope_run.py results/125-witness --audit
OPENBLAS_NUM_THREADS=1 python binary/replay125.py | cmp - results/125-witness/replay.json
python binary/plot125.py | cmp - results/125-witness/boards.svg
~~~
