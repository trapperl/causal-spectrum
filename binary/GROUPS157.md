# 157 · Discover a group, discover a question, revise a role

[Approved design and recheck](../desk/157.md) · [Derivation](../desk/157-math.md) · [Learner](groups157_meter.py) · [Evaluator](groups157_eval.py) · [Chess](groups157_chess.py) · [Driver](groups157_run.py)

This is a controlled implementation check. The pendulum uses the exact one-step specialization at the two elbow angles. Its extra switches are artificial. The chess cases are real legal moves on four constructed boards. Neither test establishes passive discovery at natural image scale.

## Which rule did the work?

- Alternating signed counts or readings expose an interaction. Bisection retains real disagreements. The physical meter is supplied. A learner proposes an address set from queries without receiving physical state names.
- In chess, a sparse difference of complete menu rows suggests which observations have to be read together. The finite substitution rule groups input spellings by equality of normalized outcome rows and retains their inverse lists. Giving the move identity changes the questions. The stale grouping is scored before refinement. The held-out move forecast also uses a supplied low-complexity rule family.
- An exact role must preserve all the answers it covers. The test distinguishes storage savings, discovering useful variables and changes in decisions. A cheaper equal-scoring baseline counts as a tie on the task.

## Protocol details

Use Python 3.12 standard library and g++ with C++17 on Linux. No learned checkpoints, external packages, GPU, networking or file downloads. The study uses integer readings, arbitrary-precision integer masks and counts, integer random draws, and the same legal generator as 156. Time and memory are measured by the OS. Run the driver from the project root. A checks-only invocation is

~~~sh
python3 -B binary/groups157_run.py --mode checks --revision development --out runs/157-checks
~~~

Use a new output directory. The smoke mode adds one explicitly non-scoring key per size and base condition. Full mode requires a clean tracked checkout at the requested revision. Only the external mailbox request authorizes the single full run.

For each size there are ten independently keyed cells and the A2 change attached to the distractor cell. Each A2 case keeps the original addresses and uses new independent draws from the private stream. For A3 all hidden products have magnitude 1,116 with a random sign. The unknown-order procedure sees the same cap across orders at a given size. On the broken two-triple family, show the residual mismatch separately from exact first-product recovery. Require both for the positive incomplete verdict. Never infer completeness from a quiet residual.

Set bits in meter input masks mean negative signs. Random color draws are independent per address, with the first three true controls stratified only by the evaluator on A and A2 test cubes. A2 evaluates the integer physical meter directly. In that stage the old prediction and a pooled version of the two new rows are controls. Each call restores a fresh model tuple and gets only the current public setting and masks. The model is hashed before and after scoring. Every signed prediction precedes all eight judge readings. The eight truth values are computed once by the judge for paired scoring. The score for signed correction and the score for completing corner 111 agree by construction.

Each acquisition arm is charged for logical calls even when a setting repeats. An exact cache belongs to one arm in one episode. A3 reuses the final singleton cube as its reference. In chess, cost the requested menus and displayed observations separately from compiling the eight referee branches. Never count the 16 nuisance values as independent games. Model byte counts use serialized payloads. They exclude interpreter, referee and time to recompute features. Report peak RAM separately.

## What to inspect

The public candidate is `summary.json`. Inspect it before publication. Each cell reports key counts, end-to-end successes, zero-based failed indices and aggregate integer totals. Paired columns list wins, losses and ties for the primary arm against each control, comparing whole keys. For A and A2 they use correct signed forecasts out of 64. Recovery columns use exact address plus coefficient. Null success means no false detection. Under the primary gate, a miss remains in the denominator even when the fallback guess is right. The full report must distinguish honestly missed keys from implementation errors. A single invalid implementation ends the study.

Keep `private-keys.json` and all `private-*.json` local. They preserve fixtures for audit, acquisition metrics, answer commitments and the first worked trace per cell. Use a small, screened illustration from the development traces in the report. The manifest digest allows the worker to identify the saved keys. No scored seeds, raw address maps or local paths belong in public results. On a deadline retain the partial totals. A partial or invalid run cannot pass.
