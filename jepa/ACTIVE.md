# Repeat, switch sensors or pause?

**The controller found 315 of 360 discrete group counts.** It gave no wrong answers and left 45 counts open. All 45 had eight groups. Repeating measurements on the same sensor could have rescued 29 of them. The other 16 needed a different sensor choice earlier in the session.

[Protocol](ACTIVE_PROTOCOL.md) · [All comparisons](results/active.json) · [Decisions](results/active-decisions.json) · [Audit](results/active-audit.json) · [Later observations](results/active-revisit.json) · [Reproduce](#reproduce)

The [persistent memory experiment](MEMORY.md) follows the 225 unresolved cases across six later opportunities with a limited measurement budget.

## A test where one sensor cannot settle the question

Each of 180 simulated scenes contains 512 different events. A sensor shows either each event's precise angle on a circle, or the center of the sector the angle falls in. The latter gives 3, 4 or 8 discrete outcomes. Sensor B uses a different visual pattern and location. We ran three matched versions of every scene.

| What changes in the scene | Correct counts | Wrong | No count | Tried B | Paused early | Mean cost |
|---|---:|---:|---:|---:|---:|---:|
| Only A shows groups | 164 | 0 | 16 | 16 | 16 | 1.70 |
| Only B shows groups | 151 | 0 | 29 | 180 | 29 | 3.92 |
| Both sensors are continuous | 0 | 0 | 180 | 180 | 177 | 4.14 |

A reading costs one unit per event. Changing from A to B costs one more unit, with no return to A in the same session. The controller checks A after 1, 2, 4 or 8 total readings, and B after 1, 2 or 4. The eight-unit cap includes setup. An early pause leaves enough budget for another legal check. On continuous cases the desired result is to withhold the count. Withholding cannot establish that the scene is continuous.

![Evidence in two matched scenes. Only switching to the second sensor reveals which one has groups.](results/paired-sensors.png)

In this example the second B reading suggested eight groups at 0.4298, just under the 0.4300 cutoff. Four readings confirmed eight at 0.6501. On the continuous twin, the controller paused after two B readings with a score of 0.2070. The [plot code](active_plot.py) gives the selection rule. The dotted A readings are controls beyond the actual switch.

### A limit that follows from the construction

A hidden scene and its continuous twin have exactly the same A observations, including the noise. A deterministic controller must take the same first action in both. If it repeats A, the next observations also match. Induction gives the same entire action sequence up to the first switch or stop. A randomized policy has the same property when the twins share its random draws.

Every hidden scene solved on B therefore costs a B probe on its continuous twin. In symbols,

$$
N_{\mathrm{hidden\ solved}} \leq N_{\mathrm{hidden\ switched}} = N_{\mathrm{continuous\ switched}}.
$$

Here the three numbers were **151, 180 and 180**. The verification checks the complete A action sequences in every pair. This is a finite limit on what the first sensor can establish. It applies even with a perfect estimator.

## Did learning the choice help?

All schedules stop immediately at the first passing score. Fixed schedules differ only in when they switch or stop after rejections. The fixed schedule selected on calibration allowed two views per sensor. It maximized the fraction of cases that received an answer minus 0.04 times mean cost over 12 legal schedules. The 360 discrete cases comprise 180 direct and 180 hidden cases. Wrong answers, views and costs cover all 540 cases.

| Strategy | Direct / 180 | Hidden / 180 | Total / 360 | Wrong | Mean views | Mean cost |
|---|---:|---:|---:|---:|---:|---:|
| Previous rule on A alone | 180 | 0 | 180 | 0 | 5.94 | 5.94 |
| A up to 1, B up to 4 | 138 | 180 | 318 | 0 | 3.13 | 3.88 |
| A up to 2, B up to 4 | 140 | 180 | 320 | 0 | 3.86 | 4.60 |
| A up to 4, B up to 2 | 174 | 158 | 332 | 0 | 4.32 | 5.00 |
| Fixed choice from calibration, 2 then 2 | 140 | 158 | 298 | 0 | 2.97 | 3.71 |
| **Learned, price 0.04** | 164 | 151 | 315 | 0 | 2.56 | 3.25 |
| Learned without change features | 160 | 153 | 313 | 0 | 2.56 | 3.26 |
| Learned, price 0.01 | 170 | 161 | 331 | 0 | 2.99 | 3.68 |
| Learned, price 0.12 | 156 | 86 | 242 | 0 | 1.85 | 2.29 |

The primary policy recovered 17 more counts than the fixed schedule selected on calibration while spending 12.2% less (1,757 versus 2,002 units). All five teachers showed this direction of change. A longer fixed schedule, four A views and two B views, recovered 17 more than the primary policy at 5.00 units per case.

**Price had a larger effect than tracking changes.** Removing the three change features cost two correct answers across 360 discrete cases, with mixed results across teachers. Both models use the current spectrum, so this comparison only tests the additional value of tracking change. Lowering the price to 0.01 recovered 16 more answers at 3.68 units per case. This came within one of the highest fixed-schedule recovery count at 26.4% lower cost. This comparison is descriptive. Selecting a new price from these results requires a fresh test set.

### Which mistakes were avoidable?

For every unresolved discrete case we replayed all legal schedules with the same gate. A missed opportunity means that some route would have accepted the correct count within the original budget. A premature pause means such a route was still available at the time of the pause.

| True groups | Direct / 60 | Hidden / 60 | Missed opportunities | Of those, premature pauses |
|---|---:|---:|---:|---:|
| 3 | 60 | 60 | 0 | 0 |
| 4 | 60 | 60 | 0 | 0 |
| 8 | 44 | 31 | 45 | 29 |

All 45 had a successful route within budget. On 29, the controller was already on the right sensor and paused too soon. On the other 16 it had left A for B, losing the chance to repeat A. Looking at every path after the fact gives an upper bound. A live policy cannot see which route would succeed.

## What if we ignore the pause?

This retrospective [audit](active_audit.py) holds the earlier choices fixed and keeps sampling the last sensor until it passes or runs out of budget. It measures how often further observation on that sensor would have changed the answer.

| Scene | Early pauses | Recovered | Wrong | Still open | Extra cost units |
|---|---:|---:|---:|---:|---:|
| Direct | 16 | 0 | 0 | 16 | 41 |
| Hidden | 29 | 29 | 0 | 0 | 46 |
| Continuous | 177 | 0 | 0 | 177 | 455 |
| Total | 222 | 29 | 0 | 193 | 542 |

Continuing after all 222 early pauses would have recovered 29 counts at 542 extra units. The remaining 193 produced no answer within budget. That puts the retrospective policy at **344 of 360** and **4.26 units** per case. At the primary price, the 29 extra successes outweighed their cost penalty of 21.68. The controller was too conservative on this test even under its own criterion. This check was added after the primary design was set.

## What if the measurement quality improves later?

We returned to **all** unanswered cases, including those that exhausted their first-session budget. In a separate session the same events were available with fresh lower noise (0.10). We tried one A reading, then paid for setup and one B reading only if A failed. No ground truth selected the sensor. The second session was a fixed intervention. The model did not schedule it or predict when conditions would improve.

| Scene | Revisited | Recovered | Wrong | Still open | Extra cost units |
|---|---:|---:|---:|---:|---:|
| Direct | 16 | 16 | 0 | 0 | 16 |
| Hidden | 29 | 29 | 0 | 0 | 87 |
| Continuous | 180 | 0 | 0 | 180 | 540 |
| Total | 225 | 45 | 0 | 180 | 643 |

The later session recovered all 45 missing counts and left all 180 continuous controls open. The 643 new cost units are outside the original cap, with 540 spent on those controls. These two follow-ups start from the original decisions independently. The later session changes observation quality and allows returning to A, so its advantage cannot be attributed to either factor alone.

## How the controller learned

We kept the five [JEPA encoders](README.md) and the [0.4300 acceptance threshold](STOPPING.md) frozen. The spectral estimator compares eigenvalues of the normalized [shared-context kernel](../docs/context.md) and checks cluster separation. The controller learns which measurement to request after a rejection. It always commits if the existing rule accepts.

The [features](active_features.py) include the proposed count, retained rank, variance ratio, eigenvalue gap, group separation, their minimum, residual spectral mass and explained variance. The full controller also tracks the change in evidence, agreement between partitions, and motion of the leading principal subspace in event space. For orthonormal bases $U$ and $V$ the drift is

$$
1-\frac{2\lVert U^\top V\rVert_F^2}{\operatorname{rank}(U)+\operatorname{rank}(V)}.
$$

This ignores rotations and sign changes within the same subspace. Two empty subspaces have zero drift and provide no positive evidence of groups. We reset change features on switching sensors.

We fitted [randomized regression trees](active_policy.py) backwards from the horizon. A future acceptance has value 1 and a pause has value 0. For each available action the model estimates the expected value at the next checkpoint minus the price of getting there. It chooses the largest positive estimate, or pauses if none is positive. Each ensemble has 64 trees with at least eight calibration examples per leaf. Predictions on B use only B evidence and its affordable horizon. The B models are fitted on all calibration streams, including those that would already have stopped on A.

At training time the simulator records every path. Rewards come from eventual acceptance, so an incorrect but confident proposal can earn a reward. Labels are used only for evaluation. A correct count must come from the sensor displaying the groups. An accidental numerical match from a smooth signal is scored as wrong. The model has no access to the noise level, family, correct count, future measurements or scene identifiers at decision time.

### Replication and limits

Calibration used 540 cases with 2, 5 and 7 sectors. Evaluation used another 540 cases from 180 fresh matched triplets, spanning four displays and five frozen encoders. Test counts were 3, 4 and 8. A noise levels were 0.15, 0.38 and 0.50. B levels were 0.15, 0.35 and 0.45, permuted within each count and display. The table gives correct counts out of 72 discrete cases and total units spent across 108 cases per seed.

| Teacher seed | Learned, correct / cost | Without change features | Fixed 2 then 2 |
|---|---:|---:|---:|
| 11 | 64 / 350 | 63 / 350 | 59 / 400 |
| 22 | 64 / 345 | 65 / 354 | 60 / 401 |
| 33 | 61 / 351 | 60 / 345 | 60 / 400 |
| 44 | 63 / 353 | 62 / 354 | 60 / 400 |
| 55 | 63 / 358 | 63 / 358 | 59 / 401 |

Matched versions share events and noise. Displays share teachers. These are descriptive results for a synthetic benchmark with known correspondences, clean references and independent noise across readings. The second sensor was designed to expose a sector representation in the hidden family. No claim is made about discovering useful interventions in real video. The simulation generates counterfactual measurements for all policies. Costs count requested views and switch charges, excluding reference images, training and compute.

## Reproduce

Use Python 3.12 on CPU from the repository root. The standalone archive includes the five encoders, four fitted controllers and all measurement summaries. For verification from that archive, NumPy alone suffices. Run the tests and the final verification command.

~~~sh
python -m pip install numpy==2.3.5 scikit-learn==1.8.0
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t .
python -m jepa.train --workers 3
python -m jepa.active_world --workers 3
python -m jepa.active_experiment
python -m jepa.active_audit
python -m jepa.active_revisit --workers 3
python -m jepa.active_verify
~~~

The verifier replays all 4,860 primary decisions, checks the paired histories and follow-up scores, and regenerates a calibration triplet, a test triplet and one later case from the encoders. Install Matplotlib and run `python -m jepa.active_plot` for the figure. Numerical results can vary slightly across platforms.
