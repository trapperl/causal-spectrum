# Causal Spectrum · CPU experiments 106–115

**Resume here.** Experiments 106–115 are complete on `binary-causal-spectrum`. Check the branch for later work before numbering a new study. The next proposal is 116. All work in this batch ran on CPU. No GPU or external run is pending for these experiments.

The model can now use a learned prediction graph to choose between explanations for what it observed. It can also design boards that make the explanations easier to distinguish. The strongest result concerns the number of observations needed on a new layout. It assumes a deterministic synthetic world, a known search window and the ability to place grains and reset the board.

## Results

| Study | What changed | Main result |
|---|---|---|
| [106 · Hidden bands](../results/106-bands/report.md) | Learn the relevant address for each row, command and state | 6,143/6,144 addresses and 46/48 exact paths |
| [107 · Visible materials](../results/107-traffic/report.md) | Two moving materials can compete for the same cell | 32/32 paths and all 143,304 contests exact. The [local audit](../results/107-traffic/audit.md) matched 69,984 cases. |
| [108 · Irregular regions](../results/108-patches/report.md) | Route proposals through a hidden two-dimensional map | 96 ordinary scenes per command gave 48/48 paths. Eight gave 0/48. |
| [109 · Drifting bands](../results/109-drift/report.md) | Infer a moving map from eight consecutive observations | 24/24 speeds and 48/48 exact 64-step paths |
| [110 · Designed boards](../results/110-probes/report.md) | Reuse one frozen graph on new layouts | Six supplied boards per command gave 48/48 paths. Shuffling gave 0/48. |
| [111 · Blocked moves](../results/111-design/report.md) | Find a coloring and compare observations to graph predictions | Three boards per command gave 48/48 paths. Stationary grains resolved 36,950 links. |
| [112 · Discover directions](../results/112-stencil/report.md) | Infer displacements from a 13 × 13 window on one layout and probe another | 48/48 direction sets from eight ordinary observations per command. Target calibration averaged 3.29 boards per command. |
| [113 · Group residues](../results/113-buckets/report.md) | Test every triple that cost 16 boards in 112 | Four boards per command gave 312/312 exact paths and all 718,848 links. Shuffling gave 0/312 paths. |
| [114 · Missing directions](../results/114-inquiry/report.md) | Ask for one more observation when no known direction fits an origin | 82/82 queries revealed a new direction, but 18 missing sets went undetected. Recovery was 87.5%, below the 90% requirement. |
| [115 · Replay and repair](../results/115-repair/report.md) | Use prediction errors to locate missing links and match material classes across commands | 144/144 primary paths exact against 120/144 for 114 on the same seeds. All 24 blocked cases required a target query for the selective policy. |

Experiments 106–113 and 115 passed their own criteria. Experiment 114 missed its direction recovery threshold. The previous [101–105 handoff](SCOPE.md) explains how the graph first asks for command and current state. A full rerun of 106–110 reproduced all five result digests before the new experiments.

### What happened to 106

Both misses occurred in world 20600003. In one group all 46 training examples showed a grain moving into an empty cell. The current cell and its actual destination tied for the highest score. The stored route chose the current cell by index. The [diagnostic replay](../results/106-bands/audit.md) changed the tie rule to prefer another equally scoring input. Just one entry changed and the original graphs then achieved 48/48. This was an exploratory change after scoring. The official result stays at 46/48.

### What the system learned and what it was given

Experiments 111–115 load exactly the [110 graph](../results/110-probes/summary.json). Its 74 bytes exclude the routing program, interpreter, probe search and per-layout link tables. The router supplies the current and destination states, command and capped proposal counts. The graph predicts the next state. The simulator generates observations and scores forecasts. It is never called by the forecast loop.

In 112 and 113 each world has its own directions. The learner intersects the positions of observed arrivals across repeated departures from each origin. A single surviving displacement certifies a direction under fixed links and complete observations inside the window. The planner then colors the board using those directions. It separates potential destinations, so even a failure to move can identify a link. On each target layout, the model compares the observed departures and arrivals with the graph's predictions under each possible direction.

For three distinct directions in this window on the 48 × 48 torus, [113's proof and finite check](../results/113-buckets/report.md) give the minimum for schedules that cover every source and keep candidate destinations disjoint. Three boards suffice for 542,208 triples. The other 234,008 require four. The count assumes the directions are known correctly. The separate stress test used every one of the 312 costliest triples from 112. Including source observations, calibration there fell from 24 to 12 transitions per command.

### What 114 learned about missing evidence

With a grain present, a departure and a new arrival at its destination must coincide. The [learner](scope_questions.py) uses both movement and stillness to rule out directions. If a site rules out every known direction, isolating its grain reveals a new one. In 72 rare-material worlds, the active model reached 112/144 exact paths against 26/144 for random queries at equal cost. In 24 ordinary control worlds it asked no extra questions. The [record](../results/114-inquiry/summary.json) preserves the failed decision.

Seventeen of 18 silent misses occurred when the material appeared on a single source site. In five missed cases more than one displacement could exactly reproduce the source data even given every other rule and the true layout. A separate [post-score check](ambiguity114.py) replayed the four target calibration boards with the decoded map and frozen graph. This exposed discrepancies in all 18 incomplete sets and none of the 174 complete ones. This check detected an inconsistency after calibration. It did not repair the scored predictions.

### What 115 repaired

The [repair learner](scope_consistency.py) checked replay errors against the known destinations of each origin. When observations ruled out every known direction, it could isolate that grain. If only a stationary grain looked suspicious, an unknown rival could also explain the failure. The learner used at most one isolated query per command across source and target combined. It never redesigned the four original target boards after seeing the answer.

To rebuild a map it counted possible and required senders at each destination. It also assumed both commands partition the sites into the same material classes, up to an unknown permutation. Solving the commands together repaired all 12,109 wrong primary links. The selective policy inferred all 14 missed primary direction sets without a target query. Across the four scored groups it used 26 target probes against 86 for the active policy. Both predicted 288/288 exact paths. The [full report](../results/115-repair/report.md) separates the conditions and controls.

The [development pilot](../results/115-repair/pilot.json) exposed a limitation. In one world, 188 sites could each take two different labels without changing the observations for either command. Both held-out paths failed despite perfect calibration replay. The [counterexample](../results/115-repair/ambiguity.json) allows arbitrary shared label maps. The scored sample did not contain this same ambiguity.

## Next proposed study · 116

Can the learner design a board to distinguish several remaining explanations at once? Use fresh worlds with both commands missing a direction, including deliberately indistinguishable blocked alternatives. Keep 115's original observation costs visible. Give the new policy one additional target board, compare with a random board at the same cost and with 115's unchanged result, and count the grains placed as well as transitions. Choose origins where the surviving maps disagree, then separate their candidate arrivals so several can be tested together. Measure remaining ambiguity, falsely resolved links and exact paths. Report which ambiguities remain under the one-board limit.

## Reproduce and verify

Use Python 3.12.16 and NumPy 2.3.5 from the project root. The first two commands cover 88 and four tests respectively. Each numbered audit checks the saved evidence and decision. Studies 111–115 regenerate the calibrations and forecasts. Verification of 114 should reproduce a failed recovery decision. The separate 115 pilot should reproduce its own missed decision.

~~~sh
python -m unittest discover -s binary -p 'test_scope*.py'
python -m unittest discover -s binary -p 'test_stencil_world.py'
for folder in results/10[6-9]-* results/11[0-5]-*; do
    python binary/scope_run.py "$folder" --audit
done
python binary/bands_audit.py
python binary/traffic_replay.py
python binary/stencil_audit.py
python binary/bucket_audit.py
python binary/replay_inquiry114.py
python binary/ambiguity114.py
python binary/scope_run.py results/115-repair --pilot --audit
python binary/replay_repair115.py
python binary/ambiguity115.py
~~~

To rerun a study from its seed, use a new destination such as `python binary/scope_run.py runs/115-repair`. Add `--pilot` for smaller development runs. The runner refuses to overwrite records. Full seeds run from 20600000 to 21500000 in steps of 100000. Timings include overlapping CPU work.

An exact path requires every cell right at every step. Motion IoU counts correctly predicted changes divided by the union of actual and predicted changes, requiring both endpoints to match. For crossing and collision events, all involved sources and the destination must match before and after the move. The two complementary paths per world are dependent. Paired comparisons use worlds as the units and require mean gains above two paired standard errors where specified.
