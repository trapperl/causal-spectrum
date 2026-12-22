# Context discovery protocol

**Question.** Can groups learned from observed changes replace the hand-written brightness rule at both stages of the selector experiment? Compare graph discovery and brightness on disagreement accuracy at update 320, using the same five training seeds, histories, teacher targets, query split and optimizer as the [ordinary response-group experiment](SEPARATION.md). Report paired differences across all seeds. No training example is paired with an alternative future.

## Learning the groups

Use the first eight ordinary four-switch training batches per seed, with 64 histories and four observed outputs each. Replay these batches in the usual order during pretraining. Group changes separately for each known output display. No simulator state, sign labels, sum of pixel values, test scenes or selection by agreement with the rule may enter discovery.

- **Graph.** Subtract the final neutral image from each observed future. Deduplicate changes and connect them by positive cosine similarity. Estimate the number of groups from the unit eigenspace of the symmetric normalized adjacency. Group rows of its projector by component and use normalized component means as prototypes. Classify a new change by its most similar prototype. The downstream loss supports a binary partition. Count the groups before testing compatibility and report failure if needed.
- **Latent.** As a separate test, take differences of learned embeddings from the ordinary JEPA teacher trained without grouping. Fit the leading axis of normalized, centered changes for each display. Split projections at their training mean. This variant assumes two groups. Use the same baseline teacher for future targets in every arm.
- **Brightness.** The previous sign of the summed response is a reference arm and a diagnostic after fitting.

Use graph or latent assignments during four-switch spectral pretraining, then freeze the resulting encoder and use that same discovery rule for the selector loss. Also train three controls using the graph encoder. Replace only the selector groups with the latent ones, shuffle graph assignments within each query, or remove the separation penalty. For an empty response group omit the corresponding directional penalty. Keep the reference heads and encoder separate from discovery.

## Evaluation

Compare all methods at 160 and 320 updates. Also select between those updates per method and seed using 64 validation layouts (indices 1216–1279, rendering seed 7017) on familiar queries, breaking ties toward 160. Use 128 unseen test layouts (1280–1407, seed 7018) and all 24 reserved queries. Half of the 49,152 decisions require the selector. Report both-flip and dim-cue accuracy, and require chance when the selector is hidden on disagreements or all cues are absent.

For group recovery, use one arbitrary label permutation per display, fixed using calibration examples only for reporting. Check the zero-sum transformation that reverses every other image column in calibration and assignment. Also remove one local patch position at a time from graph fitting and score those omitted positions. These checks concern the grouping algorithm only. They do not replace the end-to-end test.
