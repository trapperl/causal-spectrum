# Spectrum Chess · From choosing moves to observing games

Keep the same [practiced integer model](../results/spectrum/echo/model.json) and its learned grid transitions, self-play outcome counts and choice tree. No gradient updates or floating-point operations in the model. Simulators, the original external benchmark opponents, visual displays and reporting are separate.

## First comparison · What changes when the selector uses contextual equivalence?

Before testing the observer, compare three selectors on the original and follow-up [human games and openings](../results/spectrum/echo/report.md). These are reused benchmarks. Fit on the original 196,121 demonstrations. Use the same legal menus, 40 feature bytes, learned transitions and practiced value adjustment. No new self-play, new search or changes to opponents.

- **Tree** uses the original practiced policy.
- **Grouped** counts future outcomes of proposed actions, identifies equal conditional distributions by their primitive integer rows and pools evidence in the corresponding class. The player receives no actual reply from a future turn when choosing a move.
- **Local** uses the same projections, smoothing and weights with each context's own counts. The comparison to local isolates the finite-sample pooling choice. Equality of the unsmoothed empirical distributions alone cannot improve predictions on an observed row.

Use legal next-move accuracy and match points against the two fixed opponents. Record illegal first choices, top three, the changes in actual decisions and the paired opening scores. Use two-sided sign tests on the 128 opening blocks excluding ties. Report both suites, the original 512 games per player and the separate 512 from the previous follow-up. Only the 64 development games may influence new selector settings. Keep both models in the sensor comparison regardless of this result.

## Second comparison · Follow a game without a move record

The new observation test uses an additional 256 human games. Reserve the first 256 eligible games with unique accounts in lines 123,001–157,000 of the [pinned sample](BOARD-PROTOCOL.md). Exclude all previously parsed accounts, IDs and complete games. The rig replays their actions with a simulated fixed overhead camera and spatial microphones. One observation interval corresponds to one player's turn. Measure the complete game separately from an interruption of eight consecutive turns, four by each side. Require exact sequences and exact grids, and separate the score before the first returning image from later repair. No move IDs, true boards, privileged legal lists, clock readings or future observations enter the tracker.
