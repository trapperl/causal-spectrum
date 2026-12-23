# 054–055 · Which coefficient patterns persist, and which trials help?

[Implementation](free_laws.py) · [Checks](test_free_laws.py) · [051 equations and reset protocol](PEND-DISCOVER.md)

In 051 a fitted acceleration law often predicted a fresh transition accurately, yet did worse when asked to isolate the effect of velocity. Researchers also noticed that some fitted coefficients appeared to have simple ratios. Two independent studies ask how much of this can be automated.

Each study uses 16 independent blocks. A scored block has a library of 64 systems and 64 new target systems. They share the simulator family and have independently drawn payload, drag and observations. Every fit starts from fresh observations. Development uses bases 9000000–9099999. Controls within a block see the same systems. The unit for inference is the block, even for scores counting many coefficients or trials. A gain requires a mean paired difference greater than twice its standard error. A loss exceeding two errors is adverse. Other differences are inconclusive. Report each comparison separately without multiplicity correction.

## Decisions before the scored runs

* **054** requires at least 80% exact precision among the first 16 proposals and gains in precision over single and shuffled. Require at least 75% recall of certified relations under the fixed loss threshold and better replication than single. Check dense and unpenalized separately. Report false discoveries, independent rank and the 051 ratio regardless of the outcomes.
* **055** requires higher folded velocity accuracy than uniform and passive at equal observation counts. Test gains over speed and leverage separately at both tolerances. A claim about confirming more coefficient relationships also requires a gain on confirm over uniform. Compare with the initial fit to quantify the effect of more data.

The two selectors use noisy observations. Exact coefficient expressions are available only to the evaluator. No 054 result is required to start 055.

## 054 · Search across independently learned equations

Each library body supplies 512 noisy one-step fitting pairs and 128 noisy selection pairs with 051's sensor scales and arbitrary reset access. Use its existing nonlinear learner without changes. For each system, flatten the two output weights for each of 30 numerator terms, then append the three denominator coefficients. The miner receives a matrix with 63 columns. It has no access to their names, the simulated parameters or the mechanical equations.

For every one of the 1,953 unordered column pairs $i<j$, consider every reduced nonzero fraction $a/b$ with $|a|,b$ between 1 and 4 and $b>0$. Across the fitted systems compare $x=c_i$ with $y=(a/b)c_j$. Score the mean discrepancy

$$
d(x,y)=\min\left(1,\frac{2|x-y|}{|x|+|y|}\right)
$$

plus $0.02\log_2 |ab|$ for the fraction. A mean magnitude at or below $10^{-10}$ incurs loss one. Two absent coefficients offer no evidence. For each pair retain only the fraction with the lowest loss. Ties favor the numerically earlier fraction, then the earlier pair. Freeze the proposals before generating a second set of independently fitted bodies.

The small-integer preference was chosen during development after seeing approximate coincidences among unrelated terms. The unpenalized control measures its contribution. The laws, coordinate system, units and candidate family influence which ratios can be found. Ratios between coefficients with different physical units are statements about the **numerical representation in these units**. A unit change or a different normalization may change them.

| Miner | Input |
|---|---|
| Pooled | All sparse library fits |
| Single | The first sparse fit alone |
| Shuffled | Independently permute the bodies within each column, preserving the marginals |
| Dense | The dense version of each 051 fit from the same observations |
| Unpenalized | Pooled data, with the simple-fraction preference removed |

### What counts as an exact relationship?

The [051 law](PEND-DISCOVER.md) gives an evaluator-only reference. Multiply all numerical coefficients by $AD$, the common scale in the normalized acceleration formula. For example the denominator coefficient on $\cos^2 r$ becomes $-h^2$. Each cleared coefficient is a polynomial of degree at most two in payload and at most one in each drag. The reference computes these coefficients with rational numbers at the Cartesian product of three payloads (0.1, 0.4, 0.8), two shoulder drags (0.2, 0.4) and two elbow drags (0.05, 0.15).

For each pair first exclude identically zero columns. At any point with nonzero second coefficient, the ratio determines the only possible fraction. Check membership in the search vocabulary and exact equality $b c_i=a c_j$ on the entire grid. For each variable the number of grid values exceeds the polynomial degree. Successive application of the univariate root bound therefore verifies the identity for the whole parameter family. The normalized relation applies wherever $AD$ is nonzero. Individual coefficients may vanish together.

The reference yields 25 eligible links, including 13 whose ratios have magnitude different from one. Some follow from others by transitivity. A spanning forest counts 13 independent linear constraints on the coefficient vector. These are identities of the chosen simulator representation. The miner proposes them from noisy data, and the supplied mechanical equations establish which ones are true. The exact check never evaluates the learned real-valued coefficients as if they were exact.

### Scores and reading the export

| Metric | Event or numerator | Denominator per block |
|---|---|---:|
| precision | Exact identities among the first 16 proposals | 16 |
| replication | The same first 16 pass the 12% symmetric discrepancy test on a fresh sparse fit | 16 × 64 |
| recall | Exact links accepted with penalized loss at most 0.10, using each miner's own penalty | 25 |
| nonunit | Recovered links with ratio magnitude different from one | 13 |
| independent | Rank of recovered exact links | 13 |
| false | Incorrect threshold acceptances, including wrong signs and wrong fractions. Lower is better. | 1,953 |
| factor_two | The specific shoulder ratio from 051 is in the threshold set | 1 |

Top-16 precision and threshold recall use different selection rules. To calculate precision for the threshold set, divide the **count** of true acceptances from recall by that count plus the **count** from false. The false rate in the table uses all pair slots. It cannot be interpreted as the fraction of accepted claims that failed. Replication tests approximate agreement in independently learned equations and can count a false conjecture. The secondary factor_two audit asks whether the shoulder coefficient of $vw\sin r$ is twice that of $w^2\sin r$. Only the scoring function names that pair and its hypothesized ratio.

The block-zero model contains labels and ordered proposals. Each ID is a zero-based list [i, j, a, b] representing $b c_i=a c_j$. The errors field includes the fraction penalty. Take the first 16 IDs for the fixed list or the first accepted entries for the threshold list. The export retains enough rows for either choice.

## 055 · Choose informative resets for the weak velocity effect

First mine a fresh library with 054's pooled method. Freeze the top 16 as diagnostic hypotheses. For each new target body fit the same nonlinear dictionary from 256 noisy transitions with 128 independent selection pairs. Choose 64 additional resets and refit once on all 320 fitting pairs using the original selection set. The hypotheses do **not** enter reset selection. The objective is accuracy of the velocity contrast.

Each round offers 32 candidate states. Draw both angles uniformly within ±π and both rates uniformly within ±4 rad/s. Each new transition uses zero applied torque. The planner knows the proposed reset settings. Only the noisy start and end observations are provided to the refit. Noise at a particular trial index is shared across alternatives. The budget counts resets and sensor observations. Large starting speeds could cost more energy in a real apparatus.

For design only, fix the initial estimated denominator and use the union of nonzero numerator terms from the two accelerations. Let $X$ be the initial feature matrix divided by the fitted denominator, with unused columns zeroed. Start with $V=(X^T X+0.1I)^{-1}$. Provide 32 **unlabeled** target states at folded elbows with magnitude 2.45–π rad, shoulder within ±π and rates within ±3 rad/s. Form $C$ by subtracting each state's features at rest from those at its proposed rates. The actual test uses an independent sample.

For a candidate feature row $x$, form

$$
s=\frac{x V}{\sqrt{1+x V x^T}}.
$$

After selecting a trial update $V$ to $V-s^T s$. This is the inverse Gram matrix after one added observation. In the fixed-support, equal-variance linear approximation the reduction in summed prediction variance is proportional to $\|s C^T\|^2$. Actual fitting includes errors in the measured states, a learned denominator and possible changes of support. The variance calculation is a design heuristic.

| Policy | Reset rule |
|---|---|
| Targeted | Maximize $\lVert s C^T\rVert^2$ |
| Uniform | First random option from each menu |
| Passive | Same option with both rates reduced to 15% |
| Speed | Largest sum of squared initial rates |
| Leverage | Maximize $x V x^T$, using its own previous selections |
| Initial | No extra observations, used to measure gains from extra data |

For targeted and leverage use the shared integer distance ranker on the relevant feature vectors against zero. Clip vector entries to ±900 and round to units of 1/4096. The planner updates its design after each selection and collects outcomes only after all choices are fixed. It does not observe the test states, true parameters, future measurements or a hidden force label.

### Held-out scores

On 64 fresh states per body, compare both accelerations at zero torque against those on the same state at rest, also with zero torque. The difference isolates the speed-dependent component. Use clean simulated states for evaluation only. A body passes when each channel independently has relative RMS error at most the required tolerance.

* **Velocity** uses the folded-elbow range above and a 10% tolerance. **Tight** uses 5%. **Ordinary** uses elbow angles within ±2.3 rad and 10%.
* **Forecast** checks total acceleration with the same folded states and torque magnitude 3.25–5 N·m, at 10% tolerance. Accurate total acceleration can conceal errors in weak effects.
* **Terms** requires an exact match of the nonzero numerator mask, as in 051. Equivalent algebraic representations can yield different masks.
* **Confirm** counts the fraction of the 16 frozen relationships that agree within 12% symmetric discrepancy across the 64 new coefficient fits. This tests agreement with a mined hypothesis. A false conjecture can still pass that tolerance. All other scores count 64 target systems per block.

The first export contains the frozen list, the first target's selected reset states and the refitted numerator and denominator coefficients. This experiment tests the acquisition of simulated one-step evidence. It cannot establish that a physical robot can perform these resets or that the fitted law is reliable over long rollouts.
