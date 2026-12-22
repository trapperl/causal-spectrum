# Selector curriculum protocol

**Primary comparison.** With the four-switch spectral encoder frozen, does easy-first training improve final accuracy on disagreement cases over shuffling the exact same batches? Compare the five paired differences in percentage points at step 320. Use seeds 11, 22, 33, 44 and 55. Report the mean, sample standard deviation and all five values. Keep every run.

## World

Use the existing four-switch scenes. Each query names a selector lamp, two different candidate lamps and an output display. All three input lamps are distinct. A bright selector chooses the first candidate and a dim selector chooses the second. The only observed consequence is the final display. The model receives the four initial frames and the ordered query. The simulator uses the signs to construct examples. The target is a frozen embedding of the final image.

Withhold one display for each selector and unordered pair of candidates, in both orders. This leaves 72 queries for training and 24 for testing. Balance withheld displays across the roles of selector, candidate and unused lamp. Test on 128 new joint placements at indices 640–767 of the original layout permutation, with rendering seed 7011. Use all 16 sign patterns on the same scenery and timing per layout.

An easy example has matching candidates. A hard example has different candidates and requires reading the selector. Always taking the first candidate scores 100% on easy cases, 50% on hard cases and 75% overall. Report both strata.

## Matched schedules

Reuse the [frozen four-switch encoders](README.md), with baseline, exact or spectral pretraining. Share the frozen baseline teacher within each seed. Each schedule gets a fresh copy of the same initialized action weights and a single continuous Adam run at 0.0006. Use the same order-sensitive interaction for every predictor. It combines a sum of candidate reads and a selector read times their difference. This gives the predictor a prior tailored to conditional choice.

Each update uses 64 histories and four training queries with the same candidate pair. Each run gets 320 updates. The first three schedules share all batches. The fourth changes the sign distribution within early batches. All four finish with exactly the same 160 balanced updates.

| Schedule | First 160 updates |
|---|---|
| Easy first | 80 matching batches followed by 80 differing batches |
| Hard first | The same blocks in reverse order |
| Shuffled | A seed-specific permutation of all 160 batches |
| Direct | Both types equally represented within every batch |

## Evaluation

Score cosine choice between the same-scene bright and dim teacher embeddings, giving ties half credit. Report step 160 descriptively. At step 320 check the selector masked on disagreements, all cues removed, and quarter-strength flashes. The two masking checks must be at chance. Compare spectral with baseline and exact within schedules. Treat all secondary contrasts as exploratory. No choice of schedule, seed or checkpoint by test performance. This experiment isolates ordering in the second training stage. It cannot establish whether the original four-switch training stage was needed.
