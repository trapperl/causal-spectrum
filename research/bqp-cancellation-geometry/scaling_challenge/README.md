# Fixed scaling challenge V1 · 440 circuits through 1,000 wires

**Result — failed the all-cases requirement.** Of 284 circuits meeting the promise, the frozen compiler decided 114 correctly (40.1%), made zero wrong decisions and abstained on 170. Every interval contained the exact reference value. The compiler solved all 101 promised streaming cases. It missed all 160 graph cases, including 40 Clifford controls. The contrast is about which information the compiler preserves. Wire count alone is a poor measure of difficulty.

[Protocol](protocol.md) · [Results by size](results.log) · [All cases and exact probabilities](scores.csv) · [Audit of the 170 abstentions](diagnosis.log) · [Prior proof audit](../proof_audit.md)

## Scoreboard

| Circuit type | Generated | Promised | Correct | Wrong | Abstained on promise | Outside promise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random, direct simulation | 160 | 23 | 13 | 0 | 10 | 137 |
| Streaming | 120 | 101 | 101 | 0 | 0 | 19 |
| Cubic phase | 120 | 120 | 0 | 0 | 120 | 0 |
| Graph control | 40 | 40 | 0 | 0 | 40 | 0 |
| **All** | **440** | **284** | **114** | **0** | **170** | **156** |

The reference labels were 136 NO and 148 YES. A NO requires probability of one at most 1/3. A YES requires at least 2/3. Of the 114 correct decisions, 48 intervals certified the corresponding region directly and 66 excluded the opposite side under the promise. On the 156 gap inputs, 10 intervals certified GAP, 9 returned a conditional label that must not be used without the promise, and 137 abstained. No invalid intervals, wrong unconditional classifications, worker failures or operating system limit failures were observed.

There were 233 runs with queued questions left at the expansion cap. Reaching that cap can still leave a decisive interval. The test measures coverage under the fixed budget. The relative proportions of these tracks were chosen in advance and have no claim to represent typical quantum programs.

## Performance on the larger tracks

Correct decisions divided by promised cases are shown below. Time is median elapsed milliseconds per isolated worker, measured across all generated cases in the indicated group, including gap inputs. Peak memory is the largest process resident set across the three groups at that size, rounded to MiB.

| Wires | Streaming | Cubic phase | Control | Streaming ms | Phase ms | Control ms | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 21/21 | 0/24 | 0/8 | 9.9 | 173.5 | 134.9 | 54.9 |
| 100 | 20/20 | 0/24 | 0/8 | 20.1 | 162.0 | 185.5 | 56.2 |
| 200 | 17/17 | 0/24 | 0/8 | 34.3 | 149.2 | 159.6 | 57.1 |
| 500 | 20/20 | 0/24 | 0/8 | 54.1 | 198.9 | 149.5 | 61.4 |
| 1,000 | 23/23 | 0/24 | 0/8 | 94.7 | 237.5 | 179.0 | 66.3 |

At 1,000 wires the median gate counts were 3,311.5 for streaming, 25,140.5 for cubic phase and 7,431.5 for controls. The 23 promised streaming cases were all decided, and the remaining streaming case was outside the promise. The 32 graph cases were all promised. Consequently the score across the 1,000-wire group was 23/55.

Median expanded questions for streaming were 304, 614.5, 1,000, 1,000 and 1,000. Every graph run expanded 1,000. The cap prevents extrapolating a polynomial scaling law. Across all 440 cases the largest process peak was 67,912 KiB and worker times summed to 43.304 seconds, excluding the independent references, generation and startup. One short dense run recorded zero process CPU time. Use wall times and discrete work counts for comparisons. Resident memory includes preloaded libraries, and elapsed time depends on the host.

## What prevented an answer?

[Post-score analysis](diagnose.py) rebuilt the identical plans without changing the predictions.

* **All 160 graph cases** returned the full interval [0, 1]. The direct backward equation for the output stopped inside the final parity network with at most 14 wires combined. Other questions could reach earlier gates. The compiler's queue spent the available work across many questions before the direct calculation could finish. An exact sign symmetry of the retained equations independently verified the ambiguity on each graph input. Even the controls failed. The experiment cannot isolate the effect of the cubic phases on coverage.
* **The 10 random misses** never reached the question cap. Exact assignments to the retained inequalities supported both winners for each of these cases. Spending more optimization time on those same inequalities cannot decide them.
* **The streaming result** shows that the same compiler can be decisive on a long calculation when information passes through a narrow interface. Its reference calculation needed at most four active wires. The 1,000-wire result therefore gives no reason to expect that arbitrary 1,000-wire circuits can be decided affordably.

This is a stopping point for this frozen solver. The evidence does not support universal coverage. It also gives no lower bound against other classical algorithms and does not settle P versus BQP.

## How the references were checked

The [scorer](score.py) regenerated each circuit, checked its digest, and used the gates to compute its probability. It did not use the solver's interval as a reference. It cross-checked 80 dense cases against the repository's sparse simulator and checked each large-track reference on 24 additional small circuits, for 152 direct comparisons. All passed.

**Dense.** An integer vector follows the actual gates. An unnormalized H doubles the squared norm. With at most 56 H gates these squared norms fit in signed 64-bit integers. The two random body lengths produced 12/18 and 1/5 correct promised decisions, respectively. Only 23 random cases were promised, too few to infer a general trend.

**Streaming.** Append a zero register at first use, apply each gate to both indices of an integer density matrix, and trace out a wire after its last gate. A later operation cannot access a retired wire, so this leaves every future measurement distribution unchanged. The trace is checked against two to the power of the H count. This reference does not reconstruct the global state.

**Graph and phase.** After preparation, the uniform superposition has signs given by a Boolean polynomial F of degree at most three. The scorer parses every conjugated flip as a diagonal sign. It independently pulls the final XOR readout through the last H layer, producing a shift on all wires. The signed answer is the uniform mean of

$$
(-1)^{F(x)+F(x+{\bf 1})}.
$$

The exponent has degree at most two. Summing out an interacting pair x,y in a phase xy + ax + by + c gives twice the sign of ab + c. Repeated elimination evaluates the mean exactly. For these cases the controls had probabilities 0 or 1 and the cubic cases had 1/4 or 3/4. The generator intentionally constructs this bias. Success on those structured inputs alone would not establish generality.

## Chain of custody and reproduction

The runner and protocol (source revision `31ae069d2f`) preceded the seed draw (source revision `4486393b6a`). The prediction hashes (source revision `d1490c69a1`) were committed before reference scoring. This was a self-administered test. The generator and its structure were known. The solver received only the native gate list and output index.

The run used Linux x86-64, Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. From this directory, with assertions enabled, run the following to check the frozen [dense](predictions_dense.csv) and [large](predictions_large.csv) calls.

    sha256sum -c predictions.sha256
    python score.py
    python diagnose.py

Run **python replay.py** to regenerate predictions in an isolated temporary directory. The [replay wrapper](replay.py) verifies the original CSV digests and compares every field except the three resource measurements, which vary by run. To reproduce the original bytes, it adds a single trailing blank line to the temporary copy of bqp_experiment_v5.py only if that gives exactly the preregistered SHA-256. The GitHub file lacked that extra blank line present in the prediction workspace. No repository file, frozen check, or original record is modified by the wrapper. Running run.py directly in a fresh checkout would fail its byte check and also encounter existing CSVs.

In scores.csv the oracle_stat column records dense vector length, peak live streaming wires or derivative monomial count, depending on track.

**Replay check.** An initial scratch comparison was discarded because copied CSVs overlapped a live output path. The [isolated rerun](replay.log) used a separate temporary folder and the GitHub dependency bytes. It matched every deterministic field on all 160 dense and 280 large cases. Recomputed whole-file hashes differ because timing and memory are recorded. The two original CSVs still match their pre-scoring commitments.
