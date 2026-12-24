# 105 · Predict dense boards and plan for competing goals

**Passed all six checks.** After eight moves in a continuous training stream, the 102 graph predicted the complete final board for all 3,072 tested plans. It chose an optimal plan for all 384 target/protected tile pairs, including all 149 cases with a unique optimum.

| Hidden jump | Graph | Best choices / 192 | Unique best | Mean regret | Exact final boards / 1,536 | Median graph bytes |
|---|---|---:|---:|---:|---:|---:|
| Two strides | Command and current cell | 192 | 76/76 | 0 | 1,536 | 90 |
| Two strides | Original 099 | 184 | 71/76 | 0.057 | 648 | 166 |
| Three strides | Command and current cell | 192 | 73/73 | 0 | 1,536 | 122 |
| Three strides | Original 099 | 179 | 67/73 | 0.094 | 775 | 242 |

Each of 24 worlds supplied a stride, a training scene, a denser test scene and eight objectives. The two jump lengths shared these conditions. Each world and length got a separate fit. Each fit saw 32,768 labeled cells, with no reset and four actions of each sign. The algorithm supplies the command and current cell first and learns the rest of the questions and their outcomes. The byte counts measure serialized graphs and exclude the interpreter and temporary compiled lookups.

The planner compared 64 sequences of six binary choices, holding each choice for two steps. It maximized grains in a target tile minus grains in a protected tile. The experiment supplies the search, objective, 13 × 13 observation window and translation symmetry. Both methods committed their choices for both lengths before the simulator scored any plan. Exact final boards measure step 12. They do not by themselves establish perfect trajectories. The planner using the best next two steps achieved 42/192 and 49/192 optimal outcomes. The best constant action in hindsight achieved 49 and 55.

At each length require at least 90% informative goals, 90% optimal choices among them, mean regret at most 0.25, supported gains over greedy, random and hindsight constant controls, at least 90% exact final boards with a supported gain over 099, and a lower bound above −0.25 for the score difference versus 099. Compute gains within world before measuring uncertainty. Supported means exceeding two paired standard errors. All goals were informative.

[Record and fitted graphs](summary.json) · [Implementation](../../binary/scope_transfer.py) · [Tests](../../binary/test_scope_transfer.py)

Check the record with `python binary/scope_run.py results/105-transfer --audit`.
