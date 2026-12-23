# 026 · Can a glider remember the physics after one trial?

[025](CUMULATIVE-RESULTS.md) lost old equations as four active slots filled. Here each eviction saves the equation and a four-number signature in a separate archive. We measure the value of looking up one old equation, the cost of trusting it after the dynamics change, and whether recall improves an actual movement.

## Decisions fixed before the final run

Use 16 independent sequences with paired scores. For superiority require the mean paired difference above two standard errors. A difference below minus two standard errors is adverse. Treat the middle as inconclusive. Percentage thresholds below use pooled frequencies with the same number of examples in every block. These exploratory tests have no multiplicity correction. Report failures separately.

| Question | Evidence |
|---|---|
| Was the archive populated? | At least 12 of 16 blocks cover all four early response shapes at absolute cosine ≥0.98 on the reachable positive grid. Report both banks' occupancy. |
| Does the first trial retrieve the old physics? | Correct accepted match on at least 80% of return worlds (correct1). Require first_return forecast gains over active, cold and recent. |
| Does the learner reject stale equations? | On changed worlds require at most 10% harmful recalls on the first trial and fewer than forced. Report all uses, second-trial reversals, and changed-world accuracy against active. For a stronger rejection result require at most 5% harmful recalls after two trials. |
| Does retrieval preserve current knowledge? | First-probe active and novel accuracy each within three points of active alone. Require the lower bound (gain minus two SE) above −0.03. Report archive use on both. |
| Is this competitive with eight active equations? | Apply the same three-point margin separately on first_all and first_return against wide. Report both even if they disagree. |
| Does memory improve movement? | On returning worlds require goal_return above active and cold. Separately report precise_return and goal_all. Report changed and unfamiliar outcomes even if the return test passes. |

## Controlled sequence

Each block starts empty and learns from 256 gliders in eight successive groups of 32. Each family has a different perturbed mixture of three sine harmonics. The physical order is counterbalanced over each eight blocks using a randomized Williams design. The camera, known command filter and unit calibration are those of [024](SCIENTIST.md). Each training glider supplies four adaptively chosen trials followed by an independent audit. A trial is **four commands** with a camera image before and after each movement, five frames in total. The noisy first frame is shared by all four displacement measurements. There are also four blank exposures per world. Probe acquisition is batched across worlds with independent planners. [025's update rule](cumulative_memory.py) then writes the library in temporal order.

The [simulator](archive_scene.py) renders another 256 gliders with new backgrounds, gains and starting positions in randomized order. Every test world is an independent first encounter with the saved model. The deployed library is reloaded from its numerical representation. None of the evaluation worlds writes back. The experiment checks the exported state for mutations.

| Group | Worlds per block | Physics |
|---|---:|---|
| return | 64 | First four families, 16 of each |
| changed | 64 | Same sources, each rotated 0.12 to 0.32 radians in a fresh orthogonal direction before peak normalization |
| active | 64 | Last four families, 16 of each |
| novel | 64 | Unfamiliar response centered on the fourth harmonic |

These names describe the curriculum, regardless of which equations survived training. The evaluator knows the labels. The model sees only the camera-derived readings of two fixed broad-prior probes from 024. It must finish the first prediction before seeing probe two. A command for the goal test is selected using only that first prediction.

## Archive and baselines

When the four-slot learner evicts an equation, [the archive](archive_memory.py) stores its ID, rational function coefficients and the four displacements that a unit of this residual would contribute to probe one. A fifth eviction would remove the oldest saved entry. No raw prototype, movie or family label accompanies a saved function. The active bank retains its 025 update state. Count the keys and stored coefficients separately from inference time.

For the observed displacement residual $y$ and each saved signature $u$, score the marginal fit of an unknown scalar amplitude with prior standard deviation 0.42. Use the same first-frame noise covariance $N$ as 025. Lower cost wins.

$$
S=N+0.42^2 uu^\top,\qquad J=y^\top S^{-1}y+\log\det S .
$$

Read the single lowest-cost archived equation. Condition its amplitude on the observations. Accept it if its marginal likelihood is at least four times that of the best active explanation and the noise-weighted squared residual at the posterior mean is at most 9.35. Otherwise use the active prediction. With a second probe, retain the same candidate, refit using both trials, and recheck with a residual limit of 16. These cutoffs are design choices. They are not calibrated probabilities.

* **Gate** reads the four keys and scores one archived equation against the active bank. This is a read-only candidate. Active membership never changes during the test.
* **Active** uses the same four current slots with all singles and pairs. **Recent** uses only the last matched equation. **Cold** fits from the current observations alone. All three include linear and two smooth alternatives.
* **Wide** uses every available active and archived equation, and all pairs across the two banks, with no retrieval gate. It has 39 possible explanations when full, against 13 active plus one candidate. Both policies have access to the same eight learned equations. Gate additionally stores keys.
* **Forced** always uses the highest-ranked archived equation if available. This isolates the cost of accepting an old response in inappropriate worlds. Empty archives fall back to active.

The learner uses known filter structure, a supplied function family, and a programmed retrieval rule. Good transfer here cannot establish unrestricted equation discovery or robot performance.

## Scoring and verification

* First and second accuracy count endpoints within 0.025 pixel across 64 other paths per world. Both probes and their sign reversals are excluded. The two scores are separate.
* Correct recall requires accepting a stored function with absolute cosine at least 0.98 to the true return residual. The evaluator computes this after predictions. Harm means an accepted recall costs at least seven correct endpoints out of 64 compared with active alone. Its denominator is all worlds of that group. It measures a substantial forecast loss, not physical safety. Decision counts distinguish neither probe, first only, second only and both.
* The planner selects one of 625 four-command paths to a random displacement in [−1.75, 1.75] pixels. Execute that path in the true simulated world. A hit lands within 0.10 pixel of the target. A precise hit lands within 0.025. This is one-dimensional open-loop control after identification.
* Per training world, CUDA scores four probe searches, one independent 625-cost verification fixture and six matched goal searches on a corresponding test world. Smoke checks 110,000 integer costs. Only the independent fixture determines the stable digest. CPU work includes learning and inference. Simulation and scoring fall under other. Throughput divides the training count by block wall time, including the same number of test worlds.

Development bases are below 2790000. Pilot blocks use 2799500 and 2799600 with 32 training worlds each. Smoke uses 2799800 and 16 worlds. Pilot timing uses 2799400. Reserve full timing at 2799900 and the sixteen final bases 2800000 + 100j for j from 0 through 15. Full profile, budget and stopping rules are in the [4090 request](../requests/026-equation-archive.md). Require exact integer planning parity. Independent CPU replay allows one percentage point per score per block and 1e-5 per saved floating value. Discrete fields and fixture digests must match exactly.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_archive*.py' -v
OUT=runs/archive-pilot
python binary/archive_run.py --study 026 --profile pilot --stage smoke --out "$OUT"
python binary/archive_run.py --study 026 --profile pilot --stage full --out "$OUT"
python binary/archive_verify.py --summary "$OUT/summary.json" --all
~~~
