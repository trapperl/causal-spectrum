# Continuous model development checks

These are development observations, including cases used to diagnose and revise the learner. They are not a locked benchmark. Reproduction commands are in the [README](README.md#build-the-mixed-example-locally). The graph was trained once in stream order for the reported configuration. All checks below use that configuration or the named unit fixtures. The model needs no scores from earlier V1 tasks.

## What was trained

The example stream contained 104,624 bytes. It interleaved 120 simulated double pendulum starts with 1,800 commanded transitions, 12 legal chess sequences with 576 plies, and all 4,768 bytes of [context.md](../../docs/context.md) split across 38 text records. A single learning loop consumed it without resets. No photos, private navigation records or pretrained policies were used. The learner sees camera measurements and samples, not the full camera frames.

On this build the 10,557,182-byte checkpoint contained 33,585 learned phrases beyond literals, 5,237 exact empirical roles over 8,192 registered parts, 26 coarse roles, 25 joint questions, 77 selected variables and 41 active delayed relations. The file includes working state and pending evidence. It is much larger than the example stream. The average online surprise of 195,919/65,536 bits per byte excludes model size. This is not a file compression result.

Training stopped at byte 47,321 and resumed through the other executable produced the same checkpoint byte for byte as a single uninterrupted pass. Live generation, filling and planning preserve the learned counts.

## Does memory change a decision?

The [stream checks](test_world.cpp) use separate constructed sequences to make failures identifiable.

- The learner discovered four jointly useful fields at lags 2, 4, 6 and 8 when every smaller subset was independent of the answer. It predicted all 16 combinations with new distractors. All 16 combinations occurred during learning.
- Two histories followed by the same 4,096 intervening bytes led to opposite choices. The learned readout used the byte last seen after 250. Training gaps ranged from 9 to 40. No query supplied the cue as a separate field.
- A translated action rule gave 80/80 correct predictions at new absolute values under a new cue. Phrase lookup alone gave 0/80. This is transfer of a supplied type of numerical transformation.
- On a second, non-chess arrangement the model found a 28-byte region with payload starting at offset 5. It learned to read fields 2 and 4 as source and destination. It predicted all 60 checked destination edits. This is an online fixture, not a test of all possible address conventions.
- A 250-byte phrase expanded exactly. Two histories with different obsolete register contents reused a terminal forecast, retained both option masses and stayed equivalent through 300 more transitions.

[Role checks](test_roles.cpp) cover equal normalized rows with unequal totals, splitting after a contradiction, a joint question with indistinguishable marginals and a hand-calculated shared-context probability. [Query checks](test_query.cpp) compare posterior masses to enumeration, verify bounds after pruning, and verify the value of a measurement against a direct calculation over all 256 responses.

## Sensor prediction and action

[check_motion.cpp](check_motion.cpp) uses 64 new simulated trajectories from the same generator family. Each starts with seven sampled commands. Before simulating the next response, the frozen learner forecasts each of five commands and picks one by expected closeness to camera coordinate 128. The environment is then branched to check all five. The trials within a start are correlated.

| Forecast of the next horizontal camera coordinate | Total absolute error on 320 branches, quarter pixels |
|---|---:|
| First mixture before the delayed and edit stages | 8,296 |
| Repeat the last measurement | 1,077 |
| Continue the last velocity | 697 |
| Full model | 575 |

The first action's total distance from center was 1,244 versus 1,335 with no pulse and 1,227 for the hindsight best action. Over eight successive choices from each start, feeding back the actual new sensor readings, the model accumulated 5,036 quarter pixels of distance versus 11,768 for an idle rig. Mean distance was 2.46 versus 5.75 pixels, a 57.2% reduction. This tests one camera coordinate over a short interval. It does not establish upright balance.

In one diagnostic case the data generator excluded the initial command sequence 1, 4, 2. A preliminary version predicted 131 for a measured 114. This motivated adding general first- and second-order delay proposals. The final model selected delay 30, order two, and predicted 113. Given the goal of 114 it chose 2. Commands 2 and 3 both actually reached 114. This case informed implementation.

## Chess and text on the same stream

[check_stream.cpp](check_stream.cpp) starts with the saved live state. It consumes new chess traces interleaved with [quantum.md](../../docs/quantum.md) and never switches models or resets between them. The rules supply legal move sequences and score predictions. They do not constrain the model's predicted bytes. Openings can overlap with training.

| Next position given a supplied legal move | All squares correct individually, out of 20,480 | Correct on the 640 changed squares |
|---|---:|---:|
| Copy the previous position | 19,840 | 0 |
| Reveal each true square after predicting it | 19,520 | 585 |
| Greedily predict all 68 bytes without seeing the new board | 19,106 | 599 |

The free prediction got all 64 squares correct on 207 of 320 positions. Only 37 were fully correct including side, castling rights, en passant and halfmove count. Copying wins on aggregate square accuracy because most squares stay fixed. No chess games were played by this model.

On 4,873 text bytes unseen during fitting, the top byte was right 1,318 times, or 27.0%. Mean loss was 352,405/65,536 or 5.38 bits per byte. Generated text can drift into binary data. These results include revisions after observing earlier failures, including a check for a stale board alignment when the stream returned to text. Strong language skills and natural transfer between domains remain unproven.
