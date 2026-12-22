# Learning motion and revising predictions

**The system learned four operations from paired examples and combined them into all 16 motions in our simulator.** Direct pixel changes also worked. They gave better forecasts under noise than the frozen JEPA features. Both systems failed on a one-pixel shift outside the learned family.

[Method and controls](MOTION_PROTOCOL.md) · [Motion results](results/motion.json) · [Online predictions](results/motion-update.json) · [Reproduce](#reproduce)

## What changed inside the model?

We originally trained our own [1,009,088-parameter JEPA](README.md) from scratch. From a four-frame history and a button choice, it predicts a 64-dimensional representation of the future camera image. A slowly updated copy of the encoder supplies training targets.

For this study we froze the five baseline checkpoints. The main experiment uses changes in the target encoder's 896 hidden activations, before the final projection. A new [motion predictor](motion_learn.py) learns from those features. A parallel version works directly on 256 pixel differences. We also tested the final 64-dimensional features and the hidden layer at random initialization. The original button predictors were inactive. These results measure transfer to a new task. They cannot rank end-to-end JEPA training against other world models.

## When should a prediction change?

Consider two situations. In one, the usual motion fails once and immediately returns. In the other, the new motion has replaced the old one. Through the first surprise the evidence is **identical**. A system that always trusts the latest example will guess correctly in one situation and incorrectly in the other.

![After two new observations the system usually predicts the right known motion. When shown an unfamiliar shift it mostly withholds its prediction.](results/motion-update.png)

We gave the system six examples of a motion. It then had to predict the next motion before seeing each outcome. It could choose among the learned maps or withhold judgment. After observing the outcome it gave the latest evidence half the weight. We specified that update rule and the confidence cutoffs. Only the motion maps were learned. Each column below covers 320 trials with frozen JEPA features at noise 0.10.

| Evidence available for the next prediction | Correct | Wrong | Withheld |
|---|---:|---:|---:|
| No new evidence, just before a lasting switch | 0 | 320 | 0 |
| One example of the new motion | 9 | 20 | 291 |
| Two examples of the new motion | 317 | 0 | 3 |
| Three examples of the new motion | 320 | 0 | 0 |
| One exception followed by the usual motion | 320 | 0 | 0 |
| Two examples of an unfamiliar one-pixel shift | 0 | 11 | 309 |

**Speed has a cost.** Always trusting the last result got all 320 lasting switches right after one example. It also made 320 wrong predictions immediately after a one-off exception. Keeping the initial estimate never adapted to a lasting switch. Equal weighting of the entire history still produced no correct switch predictions after five new observations.

At higher noise (0.25), after two observations of a lasting change, JEPA features yielded 139 correct and 181 withheld. The pixel version yielded 236 correct and 84 withheld. Neither made a wrong prediction at that point. After five observations the two reached 300 and 319 correct respectively. Withholding judgment on an unfamiliar motion does not teach the system how to perform it.

## Can the system forecast a motion it never saw in training?

The synthetic world has four positions. A pattern can turn in place by a multiple of 90° and wrap by half the image horizontally or vertically. Training showed only an unchanged pattern, one quarter turn and the two single-axis shifts. Each batch contained before-and-after pairs sharing an unnamed operation. No motion names, counts of operations, angles or coordinates went to the learner.

For each new test case, one clean demonstration showed what to do. The model selected a learned map, then predicted the result on a **different** pattern before seeing its outcome. The table covers 7,680 trials per noise level across the 12 combinations excluded from training. Cosine similarity is 1 for a perfect direction match and near zero for unrelated patterns. The programmed comparisons receive the true motion and use the same input filtering and readout as their learned counterparts.

| Input and motion rule | Clean | Noise 0.10 | Noise 0.25 |
|---|---:|---:|---:|
| JEPA hidden features, learned | 0.9990 | 0.9153 | 0.6735 |
| JEPA hidden features, programmed | 0.9999 | 0.9162 | 0.6742 |
| Pixel changes, learned | 0.9991 | 0.9323 | 0.7195 |
| Pixel changes, programmed | 1.0000 | 0.9332 | 0.7202 |
| Untrained hidden layer, learned | 0.9990 | 0.9183 | 0.6810 |
| Final JEPA features, learned | −0.0126 | −0.0061 | −0.0034 |
| Copy the observed change | −0.0133 | −0.0103 | −0.0064 |

The pixel version led the trained hidden features at noise 0.25 in all five runs. An untrained hidden layer performed similarly to the trained one. The final JEPA features produced no repeatable operations under our fitting rule and fell back to copying. These controls leave little evidence that switch pretraining helped this particular task. Clean reference frames and centered patches make pixel differences unusually informative.

**Two clear limits emerged.** Shuffling the pairs or mixing motions within batches eliminated all replicated maps in both main versions. A one-pixel horizontal shift also defeated both, despite a clean demonstration. On 640 clean trials the learned JEPA and pixel forecasts scored 0.0153 and 0.0140, versus 0.9999 and 1.0000 with that exact shift programmed. We have evidence of composition within a restricted motion family. Arbitrary rotations, distances and unsegmented video remain open.

## Can it recognize an old memory without a demonstration?

Here the input was an anonymous panel of 512 new events. No demonstration or row correspondence was supplied. Five galleries contained 80 returning sources in total, each tested under a turn, a translation and both. An additional 80 decoys had the same visual directions but the wrong number of groups. The full programmed comparisons below use exactly the same 60-dimensional space as the learned operators.

| Rule | Right memory, count and motion ranked first / 240 | Correct links / 240 | Wrong links on returns | False links / 80 decoys |
|---|---:|---:|---:|---:|
| Earlier JEPA rule, no movement | 0 | 3 | 0 | 0 |
| Earlier programmed translations only | 79 | 62 | 2 | 0 |
| Learned JEPA maps before composition | 71 | 54 | 0 | 1 |
| All programmed maps in JEPA space | 234 | 165 | 0 | 0 |
| **Composed learned JEPA maps** | **234** | **166** | **0** | **0** |
| All programmed maps in pixel space | 240 | 181 | 0 | 1 |
| Composed learned pixel maps | 240 | 181 | 0 | 1 |

A link requires the right record and count. Motion is an additional diagnostic. The learned JEPA and programmed JEPA decisions differed on just one transformed return. That is too little to claim an advantage. Extending the earlier image-coordinate correction to all 16 programmed motions yielded 167 correct links and two false decoy links.

| Learned rule | Turn / 80 | Move / 80 | Both / 80 | Unchanged control / 80 |
|---|---:|---:|---:|---:|
| JEPA features | 55 | 55 | 56 | 54 |
| Pixel changes | 59 | 62 | 60 | 60 |

**The eight-group problem persists.** The JEPA version ranked the correct record, count and motion first on 54 of 60 transformed eight-group returns, then withheld all 60. It accepted 60/60 each at three and four groups and 46/60 at six. The pixel version ranked all 60 eight-group returns first and accepted just two. The next obstacle here is deciding when a weak memory is trustworthy.

On the [previous translation tests](ASSOCIATION.md), the new JEPA matcher accepted 32/45 and 53/80 moved cases. The old programmed shifts accepted 34/45 and 55/80. Both rejected all decoys. The separate earlier test rotated the response centers by 11.25° within a two-dimensional signal plane. Given the correct memory, analytic phase alignment estimated a median unsigned offset of 11.13°, with median absolute error 0.72°. Searching anonymously with free phase recovered 28/45, exactly the previous magnitude rule on resolved planes. This rotation has a different meaning from physically turning the patch.

## What should we build next?

The [context equivalence proof](../docs/context.md) asks when replacing one pattern with another changes any relevant response. [R136](../docs/quantum.md) extends the question to sequences of future operations in a finite linear setting. A practical test is to keep two histories distinct whenever an available sequence of actions can expose the difference. The finite results motivate this design. They give no guarantee of neural optimality.

The closest existing model family is [predictive state representations](https://papers.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html). See also [spectral learning of predictive states](https://arxiv.org/abs/0912.2385) and [action-conditioned JEPA](https://arxiv.org/abs/2506.09985). The present bank of motion maps is one building block of this proposal.

A discriminating experiment would hide a moving object behind a screen. Two histories could have the same visible endpoint but imply different exit locations and times. Compare a JEPA, a standalone predictive-state model and a hybrid on identical histories and held-out action sequences. Score future observations and uncertainty before revealing outcomes. Include isolated exceptions and lasting switches, and learn how quickly to revise predictions from evidence.

## Reproduce

The standalone archive includes the five checkpoints, prior keys and new trials. From a repository checkout, first follow the [association instructions](ASSOCIATION.md#reproduce) to create the switch checkpoints and association snapshots in the default directories. Use Python 3.12 on CPU. The training and generation stages are independent.

~~~sh
python -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t .
python -m jepa.motion_train --workers 2
python -m jepa.motion_world --workers 3
python -m jepa.motion_experiment --workers 2
python -m jepa.motion_update
python -m jepa.motion_verify
~~~

With the archive, the last command alone verifies the saved run. To replay without overwriting it, add `--out runs/repeat` to all five motion commands. Install Matplotlib and run `python -m jepa.motion_plot` for the figure. Numerical differences across libraries may affect close calls.
