# 025 · Does a mathematical library help a world model learn faster?

[024](SCIENTIST-RESULTS.md) learned a set of functions once and transferred them to new gliders. Here the learner keeps exactly one evolving library across 256 consecutive worlds. It can keep, revise, combine or evict functions. Can it solve the same new tasks with fewer observations as its library grows? Does the gain per additional world increase? Can it adapt without forgetting?

## Decisions fixed before the 16 final blocks

The independent unit is a complete sequence. Use paired differences across 16 sequences. For a positive effect require the mean difference to exceed two standard errors. A difference below minus two standard errors is adverse. Treat the interval between them as inconclusive. These are exploratory checks without a multiple-testing correction. Report the results separately, including negative outcomes. Never select a run or a checkpoint on exam performance.

| Claim | Evidence required |
|---|---|
| Cumulative transfer | Live panel accuracy improves from 0 to 128 worlds (growth) and beats both cold and recent at 128. |
| Needs less evidence | Mean first-passage probe count falls from 0 to 128 (speedup). Report the capped count, including failures. |
| Accelerating improvement | Gain from 64 to 128 exceeds gain from 0 to 64 on the same panel. Test this second difference independently of the first two claims. |
| Composition | Live beats cold, recent and the full bank without pairs on mixtures at 128. At least 75% of the mixtures choose pairs after two probes. |
| Adaptation | Live beats frozen on the changed family (stream5) and on the whole second half (late). Compare recent and raw too. |
| Forgetting and recovery | A negative original-family change from 128 to 224 indicates forgetting. Require a positive change from 224 to 256 for relearning. Report the first two and last 16 incoming worlds during the return. |
| Retained transfer | Live panel at 256 beats cold (persistence). Separately compare it to frozen at 256. |
| Compression | At 128, live minus raw on the panel, less two standard errors, must exceed −0.03 to retain performance within three points. |

Report the number of blocks with four admissions by 128, a revision during the shift, a replacement during the next two phases and a replacement on return. These are behavioral checks. An update during a phase need not identify the correct latent family.

## Worlds and control of task difficulty

Each block has fresh physics parameters, cameras, gains and an empty library. Worlds come in eight consecutive groups of 32. The first four phases introduce families A, B, C and D. The fifth rotates the D response by 0.22 to 0.29 radians in coefficient space. The sixth and seventh introduce E and F. A returns in the eighth. The learner has no access to labels, phase boundaries or the identity of the returning response.

The [simulator](cumulative_scene.py) adds perturbed mixtures of the first four sine harmonics to linear motion. The four initial shapes center on the first three modes and their sum. Their order is counterbalanced with a four-row Williams design. Each shape appears in each position four times, and each ordered adjacent pair occurs four times. E and F are other combinations of the same modes. The unfamiliar G centers on the fourth. This deliberately low-dimensional construction can yield similar functions through different combinations. Predictive transfer alone cannot identify the true decomposition.

As in [024](SCIENTIST.md), the filter, odd symmetry, unit calibration and camera geometry are known. Each incoming glider supplies four blank frames and four adaptive four-command trials from a fresh 024 experimenter. Its determinant planner considers 625 paths per trial. A separate random fifth trial audits the proposed update. Trials start from rest with a new random position. All arms see identical images. Data acquisition can be batched since each row's probes depend only on its own observations. The [course](cumulative_experiment.py) processes those records in order. It scores the current world after probes one and two **before** updating the library. No future or test-world data enter a decision.

A fixed exam of 32 new gliders is rendered separately once per block. The exact recordings and test paths are reused at world 0 and every 32 worlds thereafter. Each has four fixed probes designed from a broad prior. There are four fresh examples each of A through D, two examples of each of six unseen pairwise mixtures, and four of G. The first 28 form the transfer panel. Mixtures, A and G also get separate scores. G is excluded from the primary panel. No exam output updates the library.

## What is learned

The [memory](cumulative_memory.py) sees estimated responses, commands and noisy displacements. It subtracts the linear response and ignores residuals below 0.35 in Euclidean norm. An independent audit requires mean squared error no larger than 0.25 times the linear model's error plus 0.001. Estimate amplitude only on the four earlier trials. Normalize each candidate by peak magnitude and align signs by cosine similarity.

* For an unfamiliar candidate, keep one provisional shape. Confirm it on a second world at absolute cosine similarity ≥0.94 and recheck the compressed average on the new audit. A new confirmation displaces the least recently matched function if all four slots are occupied.
* For a match to a stored shape (absolute cosine ≥0.92), update the prototype with weight $1/\min(8,n+1)$ after $n$ observations. Use weight 0.8 for a larger change below 0.985 similarity. Retain the old coefficients if the new compressed error fails the audit or exceeds the old error by more than 0.0003. Refresh recency on either outcome.
* Each compression searches the 54 [024 rational forms](scientist_model.py) by penalized held-out interpolation error. The deployment functions have the form

$$
G(z)=\frac{z(1-z^2)}{1+c z^2}\sum_{j=0}^{d-1}a_jz^{2j},\qquad 1\le d\le6 .
$$

At prediction time compare a linear model, two smooth residual priors, each learned function and all pairs. Infer local coefficients by Gaussian conditioning and select by marginal likelihood. The rule for searching, thresholds and mathematical grammar are supplied. Which functions survive, their coefficients, revisions and combinations are learned. The portable model also keeps the raw 33-point prototypes, counters and any pending candidate for continued learning. The four-slot constraint applies to deployed functions.

## Reading the measurements

* **Live** uses the current compressed library. **Cold** starts empty in each world. **Frozen** follows live through 128 then uses an immutable snapshot. **Recent** gets just the most recently matched slot. **Raw** uses the same slots with uncompressed prototypes. A further **singles** control on mixtures keeps every live slot and removes just the pairs.
* Accuracy pools 64 endpoint predictions after each of the first two probes, with absolute error at most 0.025 pixel. Evaluation paths exclude all probes and their sign reversals. Each exam contributes 3,584 panel endpoints per block. They share a library and are not independent replicates.
* A world first qualifies when 58 of 64 endpoints are within 0.05 pixel. Count the first qualifying probe from one to four, with five for a miss. All four probes are collected. This measures evidence required, not wall time or actual early stopping. The reported count is $5-4\,\mathrm{saved}$. Multiply speedup gain and standard error by four to obtain probes saved.
* Checkpoint suffixes are 0 through 8. The stored acceleration contrast is $(p_4+p_0)/2-p_2$. Double its gain and standard error for the second difference. A positive result only describes this curriculum and score. The learner never changes its learning algorithm.
* Fitting includes CPU observation updates, library maintenance and scoring. Planning times the four active searches. CUDA checks those searches plus one independent 625-cost fixture per world. The fixture alone defines the stable digest. Timing excludes smoke in the per-block throughput and includes smoke in elapsed time.

## Reproduction

Development uses bases below 2690000. The pilot uses two 32-world blocks starting at 2699500 with stride 100 and timing at 2699400. Smoke uses 2699800 and 16 worlds. Reserve 2699900 for full-scale timing and 2700000 + 100j for the 16 final sequences, j from 0 through 15. Run from the repository root with a fresh output directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_cumulative*.py' -v
OUT=runs/cumulative-pilot
python binary/cumulative_run.py --study 025 --profile pilot --stage smoke --out "$OUT"
python binary/cumulative_run.py --study 025 --profile pilot --stage full --out "$OUT"
python binary/cumulative_verify.py --summary "$OUT/summary.json" --all
~~~

The [4090 request](../requests/025-cumulative-library.md) specifies the full profile. The runner pins the checkout, checks parity, times one full block, checkpoints each completed sequence and exports block zero. Require exact smoke parity on all 50,000 integer costs. The [verifier](cumulative_verify.py) recomputes every paired statistic. CPU replay allows at most one percentage point per score per block and 1e-5 per exported floating value. Integer metadata and fixture digests must agree exactly.
