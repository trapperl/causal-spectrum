# 134 · When should the model use influence?

[133](../133-influence/report.md) made fewer errors over 16 steps using predicted influence, but produced 100 fewer perfect familiar forecasts. All of that net loss came from worlds where the horizontal and vertical directions had the same relationship everywhere. Can the model recover perfect forecasts while retaining the reduction in total error, using only the four calibration observations?

## Freeze the rule

Use the [130 direction table](../130-forest/model.u16) unchanged, with the same estimator, [placement optimizer](../../binary/forest130.py), [readout](../../binary/read130.py) and 110 forecast graph. No training. No access to neural models or the original 133 test cases. Keep the 24 × 24 torus, 144 grains, two calibration boards per command, one paid observation with six fresh directions per line and a private 16-step forecast. The forecast consumes its own output at each step. Each world is the unit of comparison.

A site is a witness only if its directions were measured under both commands. Count distinct witnesses whose two signs agree (z) and disagree (o). The [adaptive rule](../../binary/adapt134.py) uses uncertainty alone if **z + o ≥ 16 and either z or o is zero**. Otherwise use the product of uncertainty and predicted influence. Take this threshold and unanimity condition directly from [130's table](../../binary/table130.py). Repeated observations at a site count once. One contrary witness vetoes unanimity. No true map, group label, paid reply, scored start or future command enters the switch.

| Policy | Value assigned to each eligible direction |
|---|---|
| Uncertainty (U) | The original integer variance score from 130 |
| Combined (C) | U × T, the primary candidate from 133 |
| Adaptive (A) | U on sufficient unanimous evidence, C otherwise |

For table estimate q in units of 1/4096, U = floor(q(4096−q)/1024). On each of 32 independent simulated paths from the estimated map, let t be the first step when the site is occupied, its command is used and at least one possible landing starts empty. Add 17−t to T or zero if absent. The [proof in 133](../133-influence/protocol.md#one-direction-two-possible-landings) explains why this is the first step sensitive to reversing that direction. Every policy maximizes the sum of its priority over the same universally readable placements with the same tie rules.

For the paired test, commit all questions before any reply. When A uses C, give it the very same simulated starts and commands. Compute A's question independently and require the chosen board, command, reply, completed map and scores to match the indicated control on every world. Verify legal placement, 144 new readings and correct decoding. The single-policy implementation skips generating or simulating proxy paths on U choices.

## Worlds and scoring

Use NumPy 2.3.5 with seeds [root, batch index, substream]. In order from 0 through 4, substreams supply hidden fields, calibration boards, private forecast, proxy paths and the optional exception address. Batches contain 32 worlds. Use the [129 generator](../../binary/world129.py) for both main streams. Familiar mixes globally paired and smooth regional worlds. Transfer uses irregular regions defined by eight Voronoi seeds. All three policies see the same worlds.

| Stream | Practice root | Test root | Test batches | Test worlds |
|---|---:|---:|---:|---:|
| Familiar | 16400134 | 23400000 | 0–255 | 8,192 |
| Transfer | 16400135 | 23400001 | 0–255 | 8,192 |
| Single exception, secondary | 16400136 | 23400002 | 0–63 | 2,048 |

The [practice record](pilot.json) uses batches 0–3 for each practice root. It missed two checks. All three policies produced 18 perfect familiar paths. The transfer gain over U did not exceed two paired standard errors. Keep the proposed switch. Commit code, practice results and criteria before generating any final stream.

## Six primary checks

Count incorrect cells over 16 steps out of 9,216 per world. A perfect path has zero such errors. **Require all six checks** in the following table. The question concerns fresh paired differences. The historical count of 100 is not a target on different worlds.

| Outcome | Familiar | Transfer |
|---|---|---|
| Mean error vs U | A saves more than two paired SE | A saves more than two paired SE |
| Mean error vs C | A has no more total errors | A has no more total errors |
| Perfect paths vs C | A gains more than two paired SE | Report only |
| Perfect paths vs U | A has at least as many | Report only |

For paired error differences use control minus A. For exact paths use A's success indicator minus the control's. With difference sum S and sum of squares V for n worlds, require S > 0 and (n−1)S² > 4(nV−S²) for a gain above two paired standard errors. The other three checks are raw sample comparisons allowing equality. They give no statistical guarantee of population equivalence. Report gains, uncertainty, wins, ties, losses and the direction of perfect-path changes. Transfer perfect paths were extremely rare in 133. Report them separately. A miss completes the study.

## Additional checks

* **Targeting.** Record how often each true world type used U. Compare A to the exact expected totals for a random assignment with the same number k of U decisions. For either errors or perfect paths, that expectation is (k × total U + (n−k) × total C) / n. Every world has selection probability k/n. This diagnostic involves no further random samples.
* **Exact paths.** The eight entries of exact_patterns count worlds by the sum of 4 for a perfect U path, 2 for a perfect C path and 1 for a perfect A path. Report gross recoveries and losses as well as net changes. Also record wrong directions, exact maps, overlap of control readings and errors per step.
* **One hidden exception.** Start with a smooth horizontal field and a globally aligned or reversed vertical field, then reverse the vertical sign at one uniformly random site. This is an intentionally hard diagnostic. For a fixed site each initial board covers it with probability 6/24. Two independent boards of that command cover it with probability 7/16. Both commands must cover it to expose the exception, giving (7/16)² = 49/256, about 19.1%. Conditional on the boards the probability is the number of witnesses divided by 576. Record whether the exception was paired before the question and whether a first contradiction appears afterward. Contradictory evidence can disable the table's global inference. The exception address is private. This stream cannot change the main verdict.
* **Cost.** After scoring, time [one policy at a time](../../binary/cost134.py) on 130 practice cases, 64 per group with two warmups and rotating order. Include observation decoding, planning, any proxy draws and simulation, completion and forecasting. Exclude real world generation, group assignment, simulator replies, model loading, RNG setup and scoring. Report timing separately from the paired study.

Variation is across worlds for a single fitted integer table. No adjustment for the wider experiment series or secondary analyses. This is a supplied decision rule in synthetic worlds.

## Reproduce

From the repository root run the tests and reference replays. [The runner](../../binary/run134.py) checks the frozen table hash, records the source hashes and includes all batch digests in its result hash. Environment and timings are outside that hash. The reference path checks the switch against the third 130 lookup table, selects the corresponding control question and uses the original unpacked forecast graph. It shares the control designs, generator and metric definitions.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_*130.py'
python -m unittest discover -s binary -p 'test_*133.py'
python -m unittest discover -s binary -p 'test_*134.py'
python binary/run134.py results/134-adaptive --pilot --audit --reference
python binary/run134.py results/134-adaptive --audit --reference
python binary/cost134.py
~~~

For first scoring omit the two audit flags and supply an output directory without summary.json. The runner refuses to overwrite a score.
