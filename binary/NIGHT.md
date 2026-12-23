# Experiment 003 · How much evidence is enough?

## Continue from a new chat

Use repository [trapperl/causal-spectrum](https://github.com/trapperl/causal-spectrum/tree/binary-causal-spectrum), branch `binary-causal-spectrum`. This is the binary predictive-state project. The current experiment builds on [memory bias](BIAS.md) and [the 4090 confirmation](../results/002-fresh-checks/report.md). On ten seeds, fresh checks reduced the share of accepted rules failing a separate audit from 68.67% to 15.26% under 10% noise, while losing more than half of the passing good rules. Can the learner choose how much checking each case deserves?

Check the live branch before doing anything. Follow the [mailbox protocol](../COMPUTE.md#asking-for-a-run).

- The code commit comes first. The next commit adds `requests/003-adaptive-evidence.md` with the exact reviewed revision. Once it exists, the run has been requested. The request alone does not confirm that the GPU started.
- Look for `results/003-adaptive-evidence/report.md`, `smoke.json` and `summary.json` in that results folder. Claude Code in the local VS Code session handles review, execution and screened public results. Only that machine can see the live checks and checkpoints. Leave the machine awake and the session open.
- If no results exist, check again later. If the folder exists, read the report first, including any failure. Never modify or duplicate a posted request. A new experiment needs a new number.
- Check the summary status, completed blocks and code hash against the request. For a partial run, report only completed blocks. Compare the paired costs, coverage and actual mistakes before recommending the next change.

## What the learner decides

The [simulator](night_world.py) retrieves one recurring memory per episode. It can still be right, be inverted, need a newly combined pair of old rules, need a local exception or have no useful relationship to fresh random answers. Families are balanced. Noise is independently 0%, 10% or 20% within each episode. Stress tests use 5%, 15% or 30%, longer exceptions and a shared fault in place of random answers. A fault and its paired true inversion have exactly the same observations and opposite clean answers. All policies must take identical actions on those twins.

Each of eight rounds supplies eight fitting observations and four separate checks. The [learner](night_policy.py) can keep memory, reverse it, defer, wait for another round or open a search. After opening, it can also select the best local exception or library rule. Waiting after opening pays for another search. The first round is mandatory except for the zero-evidence control.

We provide the possible actions and the form of the hypotheses. The model chooses when to use each one. It can compose stored behaviors or learn a new exception. It cannot invent arbitrary new algorithms. The [search](night_search.py) tests 96,190 candidates from 139 stored machines using signed binary dot products. A second search tests flipping memory on one of 39 endings of one to three actions. Only fitting columns select candidates. Ties use the earliest candidate. The GPU accumulates exactly representable integer scores in float32.

The [features](night_features.py) use the project's [context partitions](../docs/context.md). Before search the state groups histories by round and observed disagreement with memory. After search it adds the fit error bin, whether the winner was unique and separate check error bins for both proposals. Sparse groups fall back to their parent, then to a global choice. Backward induction learns which action has the lowest observed future cost in each group, including the option to wait. A separate development set selects a support threshold of 8, 64 or 256 examples and the fixed comparison budget.

Only 32 additional **noisy** future observations score each training or development episode. Clean answers, world labels, noise levels and the 64 longer audit sequences never train the policy. Candidate targets are split by behavior signatures up to complements on a separate panel. Every candidate remains available to search. The final audit measures generalization to new probes and held-out target combinations within this simulated family.

## How to decide whether it worked

The primary comparison is `paired.standard/fixed` in the JSON, meaning the key `standard/fixed` under `paired`. A positive gain favors adaptive stopping over the development-selected fixed budget. Treat a gain above two block-level standard errors as supporting evidence, a negative gain as adverse, and small gains as inconclusive. Also compare the fixed 24, 48 and 96 controls, always trusting memory, always searching at 96, and the adaptive policy without search. Report stress outcomes separately.

Each observation costs one point and each search costs 16. A wrong bit costs 1,024 points averaged over the prediction panel. Abstention costs 352 points per episode. These are design choices. Reported cost divides by 1,024. `coverage` is the share answered. `answered_accuracy` excludes deferrals. Check both, plus probes, opening frequency, stop counts, and predictions improved or worsened against raw memory. Distinguish selective search on valid memories from search on new combinations. Report whether it defers on random answers and fails on shared faults. The [experiment](night_experiment.py) precomputes all alternatives for fair paired comparisons. Resource charges model hypothetical effort. They do not measure GPU time saved.

## CPU rehearsal

The [small pilot](night-results/pilot.json) uses eight memories and 298 candidates. Across 7,680 standard evaluation episodes it opened a search on 11.52% of valid memories and 91.47% of new combinations. It used 38.3 observations on average, answered 77.64% of cases and got 95.99% of answered bits right. Accuracy on answered common-fault cases fell to 2.63%. These are development checks. The larger 4090 experiment has separate seeds.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python binary/night_run.py --profile pilot --stage smoke --out runs/night-demo
python binary/night_run.py --profile pilot --stage full --out runs/night-demo
python -m unittest discover -s binary -p 'test_night*.py' -v
~~~

The [runner](night_run.py) first checks the [full-bank CPU reference](night-results/cpu.json). Then it times a separate complete block to estimate the fixed workload with 20% margin plus half a second per block for output. The production plan uses 320 independently trained blocks of 12 seeds each, with 61,440 episodes per seed. Predictions within a seed share query words. The uncertainty calculation treats retrained blocks as replication units.

The [local checkpoints](night_store.py) record policy tables, seed signatures and statistics atomically. Resume replays all complete checkpoints and discards an unfinished block. Code, plan, environment and file integrity must match. The deadline includes smoke time and survives restarts. The hard limit for 003 is eight hours. A separate 25-minute progress timer stops a stalled process. Partial summaries are replaced after each completed block. No automatic retry occurs.
