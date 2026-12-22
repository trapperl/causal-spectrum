# Future separation protocol

The [curriculum study](CURRICULUM.md) found that both the correct and the incorrect futures became more similar to the prediction as training continued. Does explicitly rewarding a gap help on the same conditional choice problem?

## Primary test

Compare paired training with the extra loss against paired training with squared error alone at update 320. Report the difference in held-out disagreement accuracy in percentage points for the spectral, baseline and exact encoders. Keep all five paired seeds 11, 22, 33, 44 and 55, and report the sample standard deviation of the differences. Also compare against the original single-observation run. Only the two paired runs isolate the loss change on identical inputs.

Reuse the 15 frozen four-switch encoders, the common baseline teacher for each seed, the action heads, initial weights, Adam settings and easy-first schedule from the curriculum study. The first 80 batches have matching candidates, the next 80 have differing candidates and the remaining 160 contain equal numbers of both. Keep the 24 held-out queries and the candidate-order exclusion. Use 128 fresh layouts from indices 896 through 1023 of the original permutation with rendering seed 7014. No model selection or tuning on these layouts.

## Objectives

Every method minimizes mean squared distance to the observed unit teacher embedding, summed over coordinates and averaged over predictions. The extra term is twice the temperature times softplus of the negative signed gap divided by temperature. Fix the temperature at 0.1. The gap is the dot product of the predicted unit embedding with a direction pointing toward the correct response. For the primary test this direction is the correct embedding minus the opposite embedding on the same scene and display.

| Method | Histories per update | Extra direction |
|---|---:|---|
| Original | 64 | None |
| Paired | 128 | None |
| Separation | 128 | Matched difference |
| Context | 64 | Difference of group means within the current query and batch, oriented toward the observed response |
| Projected | 128 | Matched difference projected onto the leading training direction for that display |
| Mean | 128 | Mean oriented training difference for that display, signed for each example |

Every history has four queries. To pair an example, invert the two candidate flashes around neutral. The selector, background, layout, timing and actions stay fixed. The output reverses in all four queries. Both members are valid training examples. Both directions contribute to the loss. The predictor only sees the history and actions. Only the trainer uses teacher embeddings and differences.

The last three methods are exploratory. For context and mean, group by observed brightness change in the target image. This is a hand-designed training signal. The context approach requires no paired example. The projected and mean variants use the full training stream to estimate one direction per display before optimization. Use the uncentered second moment of matched differences for the leading eigenvector, with no brightness labels needed for the projection.

## Checks

Evaluate both 160 and 320 updates. Report overall and agreement scores, correctness on both selector flips, cosine similarities to the two futures, the signed gap and a linear brightness readout trained on training layouts only. At the last checkpoint report faint cues and verify that hiding the selector on disagreement cases or all cues on the full panel gives chance. The later checkpoint is primary regardless of the earlier score. Treat additional outcomes and cross-method comparisons as descriptive. No claims of generalization beyond this simulated task.
