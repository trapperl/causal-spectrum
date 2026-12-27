# Four switches using learned response classes

**Math actually used.** The [integer learner](switch_spectrum.py) selects observations by exact response contrast and applies [weighted contextual equivalence](../docs/context.md) separately for every action. Every measured history is checked against the frozen quotient, including multiplicity. A probe tree chooses the next action that separates the most candidate pairs. This is a new fit on the original [four-switch world](../jepa/world.py). No earlier neural weights, optimizer or gradients enter the fit.

**What changed.** The target here is the sign of observed total brightness change. The historical [JEPA](../jepa/README.md) learned a representation and selected the closer of two teacher embeddings. This test gives the learner a more specific readout. Its results cannot be compared directly with the JEPA percentages.

## What was learned

- External rendering uses the original floating-point simulator. Its camera maps radiance to unsigned bytes by rounding 128 plus 64 times the rendered value. Only these bytes reach the learner. The learner uses integer differences, counts, cross products and greatest common divisors. The target comes from observed future images in the training panel. It never receives the simulator state, lamp positions, test candidates or test answers.
- Each earlier pixel can be above, below or equal to its value in the last frame. For each action, compare its measured response distributions after a positive and a negative pulse at each coordinate. Both signs must be observed. Keep all coordinates with maximal positive total variation, comparing fractions by cross multiplication. The four learned sets contained 25 coordinates each. No rectangle or lamp geometry was given.
- Form a multiset of pulse times and signs per learned set. Ignoring positions within that set is a supplied representation choice. Across these records, require **all four** normalized effect histograms to match before sharing a response class. A missing history abstains. This certifies substitution on the measured panel, with no theorem about future noisy images. The pooled control retains times, multiplicities and signs but erases coordinate identity before fitting the same outcome table.
- For a separate diagnostic, split candidate classes by each available intervention. Maximize the number of ordered pairs separated, breaking ties by action order. The first probe separated 128 pairs. Four binary questions sufficed to distinguish all 16 classes with these deterministic outcomes. This tree is inspected separately and never supplies test-time answers.

## Replay

From the repository root with Python 3.12 and NumPy 2.3.5, use a fresh output directory.

~~~sh
PYTHONPATH=. python3 binary/switch_spectrum_run.py runs/switch-replay
PYTHONPATH=. python3 -m unittest discover -s binary -p test_switch_spectrum.py
~~~

The [runner](switch_spectrum_run.py) uses the [original protocol](../jepa/PROTOCOL.md) for scenes, seeds, batch sizes and checkpoints. It rejects a mismatch against the [published input digests](../jepa/results/four-switches.json). The evaluation panel is the previously used test split. See the [recorded outcomes](../results/spectrum/repair-switch/report.md).
