# Does requiring more evidence fix the chess result?

**No.** Requiring at least two discovery observations lost another 17 human move matches. Requiring four lost 27 relative to the original. This is a retrospective comparison on the same 64 evaluation games. It measures imitation, with no playing-strength claim.

The [replay](../../../binary/chess_spectrum_support.py) verified the original data hash, the 96/96/64 game split, the effect table and the [original scores](report.json). Across 4,515 positions, separate addresses matched 1,217 moves, shuffled classes 1,157 and response-only 821. The only change is eligibility for class sharing. One observation means one legal offer of an address in the first 96 games, counted once across both readouts. Below the floor, an address keeps its individual evidence.

| Minimum offers | Eligible addresses | Addresses sharing | Merges | Matched moves | Gains / losses vs separate | Different choices vs original |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 5,561 | 3,529 | 3,045 | 1,188 | 180 / 209 | 0 |
| 2 | 4,421 | 2,411 | 1,999 | 1,171 | 153 / 199 | 163 |
| 4 | 3,486 | 1,612 | 1,296 | 1,161 | 134 / 190 | 287 |

Each eligible group of size *k* contributes *k* − 1 merges. Of the 3,045 original merges, 1,046 disappear when single observations are excluded, 703 more disappear when two or three are excluded, and 1,296 remain. These are changes in the number of merges. They cannot identify which matches were coincidences. Repeated offers can also come from the same game.

After compiling the [referee](../../../binary/CHESS-SPECTRUM.md#reproduce-or-play-a-move), run `python3 -B binary/chess_spectrum_support.py` from the repository root. The JSON field `classes` counts matched human moves for each floor.
