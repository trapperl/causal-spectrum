# 041–043 · Which prediction should control the arm?

[Implementation](trio_world.py) · [Tests](test_trio_world.py) · [Single-link simulator](BATCH-ARM.md) · [Decay derivation](FAMILY.md) · [Prior JEPA study](BATCHES.md)

For each block build fresh models and calibrate on 768 independent episodes. Score only new test episodes. All arms use the same noisy sensors and the sinusoidal, velocity-first simulator from 028. They start at rest before every intervention. The controller receives commands, noisy sensor histories and any prior fitted memory. Only the evaluator sees the test parameters, regime labels and clean endpoints.

Use the block as the inference unit. A paired difference above two standard errors supports a gain. Below minus two indicates an adverse result. Otherwise mark the comparison inconclusive. Test the decisions below separately, with no multiplicity adjustment. The controls share all relevant draws and targets.

## 041 · Decay and memory

Can a law from [030](FAMILY.md) help decide whether to trust a previously measured joint? Each arm has one associated memory from a noisy 32-step probe. The original payload ranges from 0.10 to 1.15 kg and drag from 0.035 to 0.27 N·m·s/rad. Half of queries return unchanged. One quarter change drag alone. The rest change both drag and payload. The drag change is 0.04–0.12 toward the opposite side of 0.16 and the payload change is 0.04–0.18 toward the opposite side of 0.65.

The fixed 032 gate compares a 10-step probe at 2.625 N·m against the memory. The score is mean squared deviation in units of each sensor's noise over angle and rate. Accept at most 1.60. Declining always falls back to a fresh fit to the same ten steps. A separate unforced trial releases the joint at 0.15 radian for 24 steps. Its only role is deciding whether the memory still applies. Compare these learned acceptance rules.

| Rule | Error scores supplied |
|---|---|
| Brief | The 10-step probe score alone |
| Passive | Brief and the analogous score on the free trajectory |
| Decay | Brief and the RMS deviation of the normalized quadratic from predicted decay |
| Combined | Brief, passive and decay together |

With remembered restoring and drag coefficients $b,c$, step $h$ and $r=1-hc$, the diagnostic uses $K=rv^2+(c-hb)vq+bq^2$. Compare $K_j/(b\cdot0.15^2)$ to $r^j$ on the noisy states after release. This is an approximation under sine dynamics. Passive and combined use identical observations, so their comparison isolates the added diagnostic.

Choose thresholds to maximize agreement with the known return labels on calibration arms. Each score must stay below its own inclusive cutoff. Search the 10th through 95th percentiles in steps of 5, plus an effectively unbounded option of one million. First maximizing tuple wins. Also compare always trusting memory and always fitting fresh physics. After selecting the law, plan among 625 torque sequences as in [028](BATCH-ARM.md). Goals, precise stops and targets use the same definitions. Harm is a miss where a fresh fit would have succeeded, counted over all changed arms.

Require higher recognition accuracy for combined over passive to attribute any incremental value to decay. Evaluate combined over fixed and brief separately to measure benefits including extra observation. Require better goal success over passive for a control benefit, and report changed-arm harm and return coverage even if classification improved.

## 042 · Predictive trust

Can a learned selector keep the precision of the spectral JEPA correction and the reliability of fitted physics on new loads? Reuse [031's four fixed torque sequences](batch_host.py), 32-step noisy probe, spectral training, 256 training arms, 24 minibatches, moving-average targets, and residual ridge readout. Each readout predicts the terminal angle under one plan. The neural correction uses 64 sensor coordinates and 64 JEPA features. A matched raw correction omits the JEPA features and retains the same training labels and ridge penalty. Both add their correction to the fitted physics prediction.

Training payloads range from 0.30 to 1.00 kg. Half of calibration arms are in this interval, the others at 0.115–0.30 or 1.00–1.185 kg. Half of test arms are ordinary and the other half shifted to 0.05–0.115 or 1.185–1.25 kg, with equally likely light and heavy sides. Drag ranges from 0.02 to 0.30. Calibration and test arms use independent streams. The calibration target is each of the four terminal angles with fresh sensor noise of standard deviation 0.002 radian.

Following [003's context partitions](NIGHT.md), estimate expert quality in bins of observable evidence. Split at 0.30 and 1.00 kg using the estimated mass $4/a-1/3$ from the fitted torque coefficient. Further split by maximum absolute disagreement between corrected and fitted predictions across plans at 0.005 and 0.015 radian. For each expert count the mean fraction of plans within 0.005 radian of the noisy calibration endpoint. Add four pseudo-arms per cell, with score one for physics and global calibration mean for each alternative. This favors physics in sparse cells. Choose the highest score, breaking ties in expert order starting with physics. Use that expert for all plans on this arm.

Compare routing against physics, always correcting, their unweighted average, the raw correction and its own separately calibrated router. For improvement over the two constituent experts, require the router to beat both in overall tight accuracy. Test the same pair separately on shifted arms. A neural advantage requires gains over both raw alternatives. A development trial with narrower calibration coverage often chose the residual for every arm. Before testing we widened the calibration interval, separated light from heavy loads and added the physics prior. Absolute rates have different load mixtures from 031.

## 043 · Integrated controller

Can a single selector use returning memories and still generalize to a changed arm? Repeat 042 with independent draws and a third candidate. A memory averages fitted coefficients from eight independent noisy probes on a past arm. Each quarter of test and calibration arms belongs to one combination of ordinary or shifted, returning or changed. A changed arm independently redraws both payload and drag from its broad load group. A returning arm can therefore have prior measurements of a payload outside the neural training range. Report the changed split separately.

Add a context feature for the memory's standardized mean squared error on the current probe, with cutoffs 1.4 and 3. The full selector has 27 possible cells. Train fresh reduced selectors without neural features or without memory. **Standalone** chooses between physics and memory. **No memory** chooses between physics and the neural correction. **Raw route** replaces neural correction with the sensor-only correction. Compare all three individual sources, raw correction and the equal average of the three main experts. Each selector uses only the features available to it.

Require better overall tight accuracy than standalone and no memory for a combined benefit. Report each test separately. Require gains against raw route and raw correction for a neural advantage. Separately test all three comparisons against the individual experts, and report shifted and changed loads. Require higher exact action choice over standalone and no memory before claiming a planning improvement. A more accurate forecast can leave the chosen action unchanged.

### Common scores for 042 and 043

- Tight, ordinary, shift, tight return and tight changed measure angle errors within 0.005 radian for the indicated splits. Endpoint uses 0.025 radian. Catastrophe counts errors above 0.05 radian. Test all four plans per arm, regardless of selection.
- For each arm draw 16 independent target angles in 0.17–1.05 radians. Rank the four predicted endpoints by quantized squared distance. Choice measures agreement with the best action using unquantized truth. Regret measures the fraction with at most 0.005 radian excess absolute error. These angle-only decisions do not require a stop.
- Use and recall are selection rates per arm, including separate rates on shifted or changed cases. Multiple goals and actions on one arm share one fit. They do not count as independent statistical replications.

### Reuse a 043 selector

Given the exported model dictionary, an archive of fitted coefficients of shape (arms, 3), standard 031 probe observations of shape (arms, 33, 2), corresponding torque sequences of shape (arms, 32), and one target angle per arm, load the saved quality table. Only the neural path needs to rebuild the frozen 031 encoder and readout.

~~~python
import numpy as np
from batch_experiment import Ranker
from trio_world import Router, forecasts, plan, train_forecasters

def act(model, obs, commands, archive, targets, use_jepa=False):
    key = 'route' if use_jepa else 'standalone'
    saved = model['routers'][key]
    policy = Router(tuple(saved['experts']), np.asarray(saved['quality']))
    correction = train_forecasters(model['base'])[0] if use_jepa else None
    panel = forecasts(obs, commands, archive, correction)
    predictions, source = policy.predict(panel)
    return plan(predictions, targets, Ranker()), source
~~~

Cache the correction after rebuilding it once. This adapter is specific to the four plans and sensor protocol from 031. Testing other hosts or real hardware requires separate calibration and validation.
