# Four switches • comparison protocol

**Question.** Does the response kernel from [the context proof](../docs/context.md) make a one-million-parameter predictive model better at distinguishing histories that look identical now but respond differently to the same intervention?

## Fixed design

- Main comparison is spectral versus baseline at step 320. Report step 80 separately as a learning-speed check. Use the same final step for every model. No test-set selection.
- Third arm matches only entire response signatures. It controls for some of the benefit of providing a group-level training signal. Neither auxiliary arm receives hidden simulator bits. They use a hand-designed readout of changes in brightness after all four actions. This is additional structure.
- Pair seeds 11, 22, 33, 44 and 55. Each model sees 64 histories per update and the complete four-action panel for each history. Use identical initial parameters, batches, Adam at 0.0006 and a stop-gradient teacher updated by EMA with decay 0.995. Auxiliary coefficient 0.25 for both extra losses. Never feed the panel to the predictor.
- Each quadrant has 16 possible lamp locations. Hold out joint configurations, with 192 for training, 64 for validation and 128 for testing. Individual lamp positions can recur. Use fresh textures and pulse times. Balance all 16 response signatures within each batch and within each evaluation layout. A development smoke test used seed 900 on training data only.
- Primary endpoint is percent correct over the 128 × 16 × 4 held-out decisions using nearest of the two same-scene teacher embeddings by cosine similarity. Report per-seed results and paired differences. Predictions are generated from history and action alone. Use half credit for ties. Repeat with all cues removed. The hidden-cue result must be 50% because every response is balanced within each scene and action.
- Secondary checks include a fixed evaluation method using the training scenes to calibrate a linear readout, per-action accuracy, prediction error, target separation and spread of the context embeddings. Report failures and controls. No comparison of raw loss across changing teacher spaces as a proxy for accuracy.
- This is a test of simulated response grouping, not a general JEPA benchmark. The result depends on access to multiple interventions in identical states. It cannot establish an advantage for any particular implementation of the eigendecomposition.

## Exploratory addition

After seeing the first seed reach ceiling on validation, add a separate stress test at both checkpoints. Reduce the contrast of the earlier cue to one half or one quarter of the original difference from neutral. Keep each layout, texture, cue time, model, calibration probe and future candidate fixed. Neither the optimizer nor model selection sees these changes. This addition was chosen after inspecting validation and is separate from the primary endpoint.
