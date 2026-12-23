# 019–023 · Learning when to investigate and what to reuse

These five studies extend [the uninterrupted flight tests](PATROL-RESULTS.md). Each world starts from scratch. The evaluator can see the hidden physics. Pilots and equation learners see grayscale camera images and commands. The curiosity coach alone uses paired training rewards. No study consumes results from an earlier study in this batch.

## What would count as progress?

Every comparison uses matched worlds in 16 independent blocks of 32. Compute the mean difference in success rates and its standard error over the 16 block differences. Require a gain above twice its standard error for each specified comparison. Below minus twice the standard error counts against it. Otherwise call it inconclusive. These are decision rules for this benchmark, with no multiplicity correction or claim about real-world dynamics. Treat the individual trajectories, commands and repeated observations within a block as dependent.

| Study | Primary test | Extra check |
| --- | --- | --- |
| 019 | Hybrid beats passive during the last three transitions and memory on overall changed-world occupancy. | Report stable occupancy, quarter-pixel forecast quality and any incorrect recall. |
| 020 | Learned beats hybrid, memory and random on changed-world occupancy. | Report time spent probing and results separately on rapid and recurring worlds. |
| 021 | On representable additions, symbolic beats the old fit and dense regression on eight-step forecasts. Recover the exact terms in at least 80% of those worlds and add terms on at most 5% of null worlds. | Separately require rational over symbolic on saturated worlds to claim useful approximation beyond the vocabulary. |
| 022 | Transferred structure beats cold discovery, shuffled structure, copied parameters and the old fit on representable eight-step forecasts. | Report the absolute rate and separate results on saturated and null targets. |
| 023 | Attached beats host, old attachment and mismatched attachment on quarter-pixel endpoints. | Require additional gains over both symbolic alone and nonneural fusion before claiming the neural host adds value to the world model. |

## 019 and 020 · An experiment costs flight time

Use the existing 192-command discovery phase, a continuous 128-command mission, four consecutive visual goals and four-step planning. One quarter of worlds are stable controls. Occupancy means fraction of commands ending within one pixel of the current goal. The last-three score uses the first 14 commands of each of the final three changes. A correct or wrong recall is counted once per changing world if it ever happens. Both can happen in one world.

019 uses the 016 schedule A → B → C → B → A → B. Compare ordinary pursuit with a 16-command passive update, active probing with and without episodic recall, and a hybrid that looks for recognizable mechanics during pursuit. The hybrid spends no commands on dedicated probes.

020 uses half rapid changes to new regimes (015), half recurrences (016). At alarms in an independent training mission, fork a synchronized twin with the same state, goals and noise. Assign one twin to purposeful probing with memory and one to ordinary pursuit with memory. Count the difference in goal hits over the next 16 commands, including the cost of probing. Fit ridge regression using a bias, prediction error, speed, distance, proximity, time to goal change, whether the pilot coasted and availability of learned memories. Freeze the rule before scoring. Compare probing when predicted gain is positive with never probing, always starting a probe at an alarm, and a coin with the training set's predicted probe frequency. The coin matches a nominal probability, not a guaranteed number of commands.

## 021 · Can the model write down an unfamiliar force?

[inquiry_scene.py](inquiry_scene.py) defines the simulator. The fitted dynamics begin with the nine old features of 012. These capture drift, inertia, thrust and single-axis currents. Velocity is clipped at six pixels per axis and position wraps on a 32 by 32 torus. Each block has four examples of each row.

| Hidden case | Extra term or terms |
| --- | --- |
| none | No added force |
| saturating | A spatial wave passed through tanh with input gain 4 |
| wave | A spatial wave |
| thrust | A wave times a signed command |
| inertia | A wave times one component of velocity |
| joint | A wave times both a velocity and a command |
| mixed | A wave and a second wave gated by a command |
| double | A velocity-gated wave and a second wave gated by velocity and command |

The learner in [inquiry_math.py](inquiry_math.py) takes 257 frames and 256 independent random commands. After fitting the visual detector it estimates velocities from wrapped differences. It excludes missing and near-clipped responses. Each candidate factor has one learned two-component coefficient. Its integer code is [m, k, c, v, a]. X and Y are pixel coordinates times π/16. The wave is sin(mX + kY) for c = 0 and cosine for c = 1. Each of v and a selects no multiplier, x, or y. A zero code denotes padding.

Building phases from sums of unit directions up to order five, identifying opposite phases and removing existing features gives 536 possible factors. Search by reduction in joint squared error after projecting out the existing span. Try up to three factors. Keep an improvement only when the last quarter of transitions reduces mean squared loss by more than 17% and 0.00015. Refit coefficients on the full discovery set. The old control gets the nine features alone. The dense control uses ridge on all factors scaled by 0.2 in addition to the original nine. Its scaling and penalty are fixed, so results concern this particular dense control.

[inquiry_refine.py](inquiry_refine.py) can replace any one selected factor z with a learned vector response

$$
R(z) = \frac{u z+b z^3}{1+c z^2}.
$$

Search c over zero and 37 logarithmically spaced positive values from 1/16 to 32. Fit the two vector numerators by regression. Require validation improvement over 35% and 0.00025. Refit all terms together. This stage reuses the discovery validation tail. Only the subsequent forecasts measure generalization. The exact saturating function is absent from both searches.

The model chooses factors, signs, directions, coefficients and whether to use a rational response. Humans supplied the operators, family of candidate responses and test worlds. Success is recovery or approximation of hidden synthetic physics. It cannot establish a mathematical result new to science.

Use 16 fresh starts per world. Observe two frames, then forecast open loop under eight new commands sampled in pairs of repeats. Count one-step hits within 0.1 pixel, four- and eight-step hits within one pixel and strict eight-step hits within a quarter pixel. A missing initial observation fails. Score exact unordered added terms and maximum component error of 0.05 on all 384 representable worlds. Count false additions in 64 null worlds, rational selections in 64 saturation worlds and spurious refinements elsewhere. The optional trace includes simulator answers only for retrospective evaluation.

## 022 · What moves between worlds?

Fit a source with 256 commands. Generate a second world with the same additional factors and independently drawn camera, old dynamics and coefficients. Give every target estimator the same 29 frames and 28 commands. Refit the coefficients for inferred source terms, or discover from scratch, borrow the previous world's terms cyclically, reuse source weights unchanged with the target camera, or fit the old nine terms. Report the same independent forecast panel. This tests a known relationship between tasks, with no oracle choosing which terms to keep.

## 023 · A real JEPA attachment

Fit one repository [JEPA](../jepa/model.py) per block for 40 minibatches of 64 examples. For each world there are 80 training histories of four frames and four possible future images, one per thrust followed by three coasts. Subtract the learned background and pool to 16 by 16. Freeze the network and fit per-world regression heads to visually estimated endpoint displacements. Test on 64 independent histories per world with four possible commands, or 131,072 endpoints. Report success within one pixel and within a quarter pixel.

All heads get observed phase, velocity and command. Compare the host with its predicted embedding, that host plus two displacement coordinates from the discovered model, the original nine-term model or another world's model, and controls with no neural features. Also score direct symbolic forecasts without a readout. The small export includes the first world's camera, equations, heads and the seed. Rebuild the neural host using inquiry_jepa.retrain and the original training block. The attachment tests one small JEPA, with no language model involved.

## Common controls and replay

021–023 also fly for 32 commands in each scored world with a new visual goal. Compare final-eight occupancy at one and half a pixel. The controllers use sparse versus old motion for 021 and 023 and transferred versus cold motion for 022. This separate planning audit uses neither rational refinements nor JEPA readouts. All 625 four-command plans per decision use integer arithmetic, with the same tie handling and terminal braking as 012.

CPU handles learning, rendering and evaluation. CUDA performs the overnight planner search. Each smoke compares every plan cost with CPU, including an independent integer fixture. Full runs check counts and keep a fixture digest per block. Times include all experimental arms. The fit phase includes discovery for pilots, symbolic fitting and any extra training or control fits. Planning includes data movement. Other time includes simulation, scoring, visual feedback and online updates.

Reserve base (study number + 2) × 100000 plus 100 times the zero-based block index. 020 uses base + 1 for recurring worlds, +10000 and +10001 for trainer twins. 022 uses +20000 for targets. Separate streams isolate discovery, forecasts, goals and JEPA panels. Smoke uses 2099800. Timings use the first production base minus 100. The CPU pilot starts 500 earlier than production and times 600 earlier.

From the repository root use a fresh directory under runs for each pilot.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_inquiry*.py' -v
python binary/inquiry_run.py --study 021 --profile pilot --stage smoke --out runs/pilot-021
python binary/inquiry_run.py --study 021 --profile pilot --stage full --out runs/pilot-021
python binary/inquiry_verify.py --summary runs/pilot-021/summary.json --indices 0 1
~~~

The CUDA-only test may skip on CPU. For a published result supply the path to summary.json and use --sample 3 or --indices 0 1 2. Replay checks all block sums and paired statistics, then regenerates selected blocks. Require exact fixtures, denominators and discrete model fields, at most 1e-5 absolute error per saved floating coefficient and at most one percentage point per score per block. Include index zero for the model comparison.
