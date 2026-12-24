# 104 · Plan for a target while protecting a second region

**Missed.** Asking about the command first met the planning thresholds in ordinary worlds and missed them on dense boards. The original graph achieved more optimal choices in both settings.

| Test distribution | Graph | Best score / 192 | Correct on unique best | Mean regret | Exact final boards / 1,536 |
|---|---|---:|---:|---:|---:|
| Ordinary | Command first | 177 | 90/99 | 0.109 | 725 |
| Ordinary | Original 099 | 188 | 96/99 | 0.026 | 1,171 |
| Dense | Command first | 157 | 60/78 | 0.370 | 710 |
| Dense | Original 099 | 178 | 71/78 | 0.120 | 904 |

Each of 24 worlds supplied eight consecutive training transitions and two independent transfer scenes with the same hidden stride. Initial grain probability rose from 22–38% to 42–54% and obstacle probability from 4% to 16%. Both changed together. Eight disjoint pairs of tiles per board defined the objective, grains in the target minus grains in the protected tile. The planner searched all 64 binary sequences of six commands held for two steps each. Both methods chose before revealing any transfer outcome. Ties count as optimal. Regret is the loss against the best score in the menu.

The ordinary-board final-state difference was adverse for the command-first graph at −29.04 ± 10.57 percentage points. The dense difference of −12.63 ± 13.75 points was inconclusive. Compute paired uncertainty across 24 worlds after averaging within each world.

Each domain required 90% informative goals, at least 90% optimal among informative goals, mean regret at most 0.25 and supported gains over greedy, uniform and hindsight constant-command controls. The lower bound for mean reward versus the original had to exceed −0.25. Dense final-board accuracy also had to improve by more than two paired standard errors. All goals were informative. Dense planning, reward retention and the endpoint gain missed.

[Record and graphs](summary.json) · [Implementation](../../binary/scope_plans.py) · [Tests](../../binary/test_scope_plans.py)

Check the record with `python binary/scope_run.py results/104-plans --audit`.
