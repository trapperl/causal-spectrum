# Delayed relay protocol

**Primary comparison.** On a three-action rollout using the original action heads recurrently, compare spectral grouping with the baseline at update 320. Score the correct future on unseen layouts and unseen ordered action triples. The exact-grouping arm controls for providing a structured signal. Record paired differences over seeds 11, 22, 33, 44 and 55. No selection by test performance.

**Secondary architecture.** Run all three training methods on a gated control with the same parameter tensors. The first two actions apply learned reads of the encoded history. Multiply their outputs elementwise, scaled by the square root of the latent width, and use the third action to choose the output projection. This gives the model a symmetry and pairwise interaction bias. The recurrent version receives neither bias explicitly. Compare training methods within each architecture.

## World and split

1. Four lamps each flash one of two signs during the first three frames, then the scene goes neutral. Supply the same initial history for all interventions in a panel.
2. Latch one lamp's sign, compare it with another lamp, and finally reveal the result on the selected display. The first two operations change a hidden register only. Equal signs produce a bright response and unequal signs produce a dim one. There is no intervening input or intermediate loss.
3. Of 48 ordered triples with distinct inputs, withhold one output per unordered pair in both input orders. For pairs 01, 02, 03, 12, 13, 23 the held-out outputs are 2, 3, 1, 0, 2, 1. Test all 12 withheld triples. As a matched diagnostic also test the 12 training triples whose display is distinct from both inputs. The other 24 training triples allow a display to be one of the queried lamps.
4. Use the original disjoint layout split, with 192 train, 64 validation and 128 test arrangements. Every evaluation layout has 16 input combinations with identical background and pulse timing. Reuse the original panel seeds. Evaluate each checkpoint using the teacher for that run. Score cosine choice between dim and bright futures for the same layout and display. Count ties as half. Each test condition has 24,576 choices, correlated within scenes.

## Budget and checks

Train from scratch in batches of 64 balanced histories. Sample one training triple per unordered pair per update and share these six paths across the batch. Baseline, exact and spectral receive identical initialization, data, paths, optimizer and teacher settings. Only the two auxiliary arms extract brightness changes from observed final images. Kernel strength is 0.25. Keep Adam at 0.0006 and EMA at 0.995. Evaluate at 80 and 320 updates, with the latter fixed as the primary checkpoint.

Check cue removal and mask a required input separately. Both should yield 50%. Measure full-history performance on familiar paths, dim the cues to quarter strength, and measure training-only linear readouts of pair responses and the product of all four signs. Include teacher separation and effective rank to detect collapse. Treat secondary tests as descriptive. This task checks whether four-frame histories support a delayed comparison. It cannot demonstrate long-term memory, physical causality or general reasoning.
