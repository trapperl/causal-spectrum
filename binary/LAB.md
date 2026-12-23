# Causal Spectrum lab · What the two machines learned

## Try it

From a checkout of `binary-causal-spectrum`, open either HTML file directly in a modern browser. Both work offline. GitHub's file viewer displays source.

- [Mystery Machine](mystery-machine.html) chooses its own tests of a new device. Watch the forecast, make your own interventions, look for the contradiction after press 48 and try a goal. See the [009 design](MACHINE.md) and [4090 report](../results/009-mystery-machine/report.md).
- [World model lab](world-lab.html) fits an action-conditioned model from recorded transitions. Pause and drag the slider to change the training budget. Change the interaction order to see the cost of missing terms. The simulator has the answer key. Only observed training rows enter the fit. The animation is deliberately slowed for inspection. See the [010 design, CLI and adapters](WORLD.md) and [4090 report](../results/010-world-model/report.md).

The lab uses the first development world at base 1198100. At 64 observations per button and order two, it reproduces the [development model](world-results/model.json). For this world, it predicts all 256 audit examples but only 240 of 256 transitions at wholly new switch settings. Save this model exports the current fit for `world_cli.py`. Lower budgets produce different models.

Try switch setting 8, start 0 and goal 4. The learner predicts C then D. The machine follows 0 → 11 → 4. Now try goal 12. The learner predicts A then C, but the machine follows 0 → 9 → 4. The goal check uses a copy and never trains on these readings.

## Use the exported 4090 model

This is a separate machine, selected in advance as world zero of block zero. With the repository's Python and NumPy, try a fixed setting absent from all of its training examples.

~~~sh
M=results/010-world-model/model.json
python binary/world_cli.py plan "$M" --state 0 --goal 1 \
  --controls '[{"switches":9,"button":0},{"switches":9,"button":1},{"switches":9,"button":2},{"switches":9,"button":3}]'
~~~

The [saved model](../results/010-world-model/model.json) predicts A then C. Replaying the simulator gives 0 → 11 → 1. No single press can reach 1 at this setting from 0. The host needs only the model and the [standalone client](world_cli.py) with [world_model.py](world_model.py) to plan.

## What survived the tests

The RTX 4090 completed both studies. In 009 local repair recovered on all 262,144 machines. Complementing a single unit is easy to detect, and resetting everything leaves very little time to relearn. That result establishes a useful controlled baseline.

In 010 each of 8,192 worlds was learned independently. On the default budget of 256 observed transitions, the model predicted 97.69% of held-out states at familiar switch settings. On entirely new settings it started at 88.86% and reached 70.92% after eight steps. It achieved 86.29% of eligible two-press goals. With the right model attached, a small alarm classifier improved from 63.40% to 88.17%. Using another world's forecasts gave 63.92%. The host received the same alarm labels across conditions. The attachment had the additional information from learning the transitions.

These are tiny, fully observed machines. All 106,496 fits took 1.60 seconds in aggregate on the batched path. The complete 010 job from smoke took 15.5 seconds. The bottleneck for this research is the scope of the world and the quality of the tests. A two-input model dropped to 9.03% exact on three-input rules. Allowing three inputs recovered 97.33%. The right degree was supplied in that comparison.

## Independent checks

The browser comparison checks all 1,024 predictions in each of six fits against Python. The replay commands below matched the published block scores and digests on another CPU. The 010 replay also reconstructs the saved model. The viewer is independent of benchmark timing.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_lab.py' -v
python binary/machine_verify.py --summary results/009-mystery-machine/summary.json --indices 58 26 3
python binary/world_verify.py --summary results/010-world-model/summary.json --indices $(seq 0 63)
~~~

## Recommended next test

Give the learner a mixture of worlds with unknown interaction order, imperfect observations and hidden state. Use a separate validation budget to decide when to add higher-order terms, request an observation or abstain. Compare against fixed degrees and a trained baseline receiving the same data. For a neural host, fix the encoder and train identical heads with no attachment, the correct attachment and an unrelated attachment. Count the cost of learning the world model. Measure goal success and recovery over longer trajectories. This would test whether the benefit persists when the feature family and the state are no longer given.
