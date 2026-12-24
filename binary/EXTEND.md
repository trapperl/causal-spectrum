# Causal Spectrum 093–095

Can one integer learner remember more rules, use different rules in the same world, and find new inputs when the old ones no longer explain motion? These are three independent tests. The common learner [selects byte positions](lag_core.py), counts training outcomes for successively longer prefixes of those positions and votes for the next cell state. Training uses no backpropagation. The simulator supplies observations and scores predictions. Candidate construction, the observation window and the memory policy are supplied by the experiment.

| Study | What the learner must do | What the experiment supplies |
|---|---|---|
| [093](extend_pressure.py) | Learn and recall three unfamiliar rules under a byte limit | Familiar rules, fixed inputs, surprise thresholds and a replacement policy |
| [094](extend_mixed.py) | Infer which learned rule predicts each part of a world | Three familiar rules and a choice indexed by row and observed cell state |
| [095](extend_inputs.py) | Discover which distant cells matter for a jump | A square search window, paired commands and separate training sets for each geometry |

## What counts as evidence

Each scored study uses 24 independent worlds or board pairs. Pool counts for each metric within a world, then average the world scores. Compare methods on the same worlds. Report mean gain and one standard error (SE) of the paired differences. Positive favors the candidate. A gain above two SE is supported, below minus two SE is adverse, and otherwise inconclusive. A lower bound is the gain minus two SE. Decisions use unrounded values with no multiplicity adjustment. Every required check must pass. Report misses, including failed exposure checks.

Motion IoU divides correctly predicted changed cells by the union of actual and predicted changes. Both endpoints must agree for a correct change. A model that copies the board receives no credit for unchanged background. During an uncorrected rollout the model's previous prediction supplies its starting state for that transition.

In the full runs of 093 and 094, reproduce the frozen 081 conditional model from 128 training boards with seed 18100000 and streams 75001 and 75005. Require the original ten positions and model digest. Evaluate 531,441 integer votes and compile three tables of 59,049 one-byte predictions each. The familiar rules slide with the command, reverse the command, or only fall vertically. In 128 × 128 worlds the learner sees occupancy, commands and external changes including rain and drainage. Exclude walls at the rim and the two edited rows, leaving 15,624 scored cells. Never reveal hidden rules, switch times or scoring masks to the learner. Diagnostic controls using hidden information are separate.

## 093 · Memory under pressure

[092](../results/092-continual-recall/report.md) left space for every new rule. Here each stream lasts 65 steps. Thirteen segments of four to six steps alternate familiar rules with three introductions and three returns in independently shuffled orders. The new rules move diagonally only, horizontally only, or straight up into free space. There are 72 returns. Use streams 84003 and 84004 for boards and rain, 93001 for balanced command pairs and 93002 for the hidden schedule.

[Memory](extend_slots.py) retains one prediction table per slot. Dense slots also retain three 64-bit counts for every key. Compact memory recycles a single count array when allocating a new rule. Only the newest allocation can be refined. Older tables remain readable until overwritten. Charge each world for the familiar tables, ten addresses, active index, write cursor, command coverage and all allocated slots, including empty ones. Temporary prediction arrays and audit data are separate.

| Method | Slots | Writable | Persistent bytes per world |
|---|---:|---:|---:|
| compact3, primary | 3 | 1 | 1,771,529 |
| dense2, budget limit | 2 | 2 | 3,129,655 |
| compact2, capacity control | 2 | 1 | 1,712,479 |
| dense3, over budget | 3 | 3 | 4,605,881 |

Keep the 092 policy of circular allocation, refinement above 1% error and novelty above 5%. On a surprise, extend the active writable rule if its command is new, otherwise allocate. At every step issue the ordinary prediction before observing the outcome. After observing it, also rank the existing tables by error and issue a separate forecast for the next step **before writing any counts**. Score this probe on the second step of each return. A pristine return reuses the learned slot from the end of the introduction with no intervening write through the first return observation.

Require all of the following for compact3.

- Dense2 must displace at least one introduced rule before its return on every board. Overall activity must reach 5%.
- Mean motion IoU must reach 0.80 over the last two steps of introductions.
- Strict return probes must reach 0.80 with supported gains over dense2 and compact2 and a lower bound above −0.02 versus dense3.
- At least 90% of returns must be pristine. Ordinary second-step return IoU must reach 0.80 with a supported gain over dense2.
- Familiar IoU after each first step must reach 0.90. At most 1% of all familiar steps may create a slot.

Report displaced rules, allocations, replacements, writes, pristine returns by law, all motion comparisons and memory costs. Equal-slot comparisons distinguish improved storage capacity from improved prediction at a given capacity.

## 094 · Mixed physics

Each of 24 worlds has twelve hidden horizontal bands without barriers between them. Each band has six rows plus a multinomial share of 54 extra rows. Each familiar rule occurs four times with no adjacent repeats. A grain moves according to its departure row and can adopt a different rule after crossing a boundary. Use stream 94003 for this layout and 94001 and 94002 for independent calibration and transfer scenes. Initial grain probability is 32% before adding 1% obstacles, rain probability is 25%, and adjacent commands are balanced.

Observe 32 calibration transitions. For each row and current state (empty, grain or obstacle), accumulate prediction errors for the three familiar tables. Select the lowest-error table, breaking ties by lowest code. Freeze the 384-byte map before opening a fresh board under the same layout. Compare with a single global choice, a single choice per row, the local map shifted by 63 interior rows and a diagnostic using the true rule at the source row. The last control uses the row above for empty sites. It cannot influence the other forecasts.

Lock eight self-fed predictions before revealing any transfer outcomes. Separately predict each step from the true previous board. Sensitive cells are those where the three homogeneous simulated outcomes disagree. Interface cells are sensitive cells in the first row of a lower band. Credit a diagonal crossing only when both departure and arrival cells are correct before and after the move.

| Required metric | Minimum | Required supported gains |
|---|---:|---|
| One-step sensitive accuracy | 0.80 | Global, shifted |
| One-step interface accuracy | 0.80 | Global, shifted, row only |
| Exact diagonal crossings | 0.80 | Global, shifted |
| One-step motion IoU | 0.90 | Global, shifted |
| Self-fed motion IoU from step 7 to 8 | 0.80 | Global, shifted |

All 24 worlds must be eligible for each required comparison. Require at least 5% activity and an average of 50 diagonal crossings per world over transfer. Report counts, eligibility, map agreement and the diagnostic scores. This tests transfer within a fixed hidden layout. The horizontal grouping is supplied.

## 095 · Discovering distant inputs

Use 64 training and 24 held-out 64 × 64 boards with wraparound edges, 22–38% grain probability and 4% obstacles. Share boards across geometries and fit a fresh learner for each. The signed stride is chosen by the command. For each of (0, 2), (2, 1) and (1, −3) in row and column coordinates, a grain jumps two strides if the midpoint and destination are empty. Either direction of arrival also matters. All four signed offsets are absent from the old 081 input list.

Search the 169 observed bytes in a 13 × 13 window plus the command. Select ten inputs by greedy conditional agreement on 4,096 training centers, each observed under both commands. The selector never receives a stride. Train the same integer voter for each selected layout and three controls using the same 524,288 examples per fit. Controls are the ten translated 081 positions, ten random inputs retaining the old center and command ranks, and an oracle given only the center, command and four relevant offsets. There are twelve fits. Streams 95001–95005 draw training boards, test boards, paired samples, random layouts and probes respectively. Break selector ties with the study seed plus the zero-based geometry index.

Freeze all fits before opening test scenes. Predict both commands and all intervention probes before scoring any outcome. For each of 16 disjoint windows per board and each signed offset, compare two inputs differing only by a distant wall inside that window. All ten old inputs stay identical while the correct center outcome flips. Both answers must be right for credit.

Require at least 5% activity and 5% command-sensitive cells for every geometry. Each of the following must reach 0.90 on **every** geometry. Average geometries within each board for paired comparisons. For each metric require supported gains over old and random inputs and a lower bound above −0.02 versus the oracle.

- Motion IoU across both commands.
- Both commands correct on cells whose outcomes differ by command.
- Both members of the matched wall probes correct.

Report selected addresses, recovery of all six relevant inputs, results by offset and model sizes. Exact input recovery is a separate diagnostic. This tests discovery within the supplied search space, with no test-time adaptation or 081 pretraining.

## Reproduction

| Study | CPU and CUDA smoke | CPU pilot | Reserved full | Full work in addition to any 081 votes |
|---|---:|---:|---:|---|
| 093 | 19299800 | 15200093 | 19300000 | 1,115,947,008 candidate cells including probes and empty slots |
| 094 | 19399800 | 15200094 | 19400000 | 37,748,736 calibration and 31,457,280 transfer cells |
| 095 | 19499800 | 15200095 | 19500000 | 199,680 scored rows per fit and 7,188,480 integer votes total |

Development seeds are separate and carry no scientific decision. The [runner](extend_run.py) checks smoke against [CPU fingerprints](extend-results/cpu.json), verifies exact integer agreement across devices and rechecks recorded statistics to 1e-12 absolute tolerance. The [job script](extend_job.sh) checks the pinned checkout, suite and GPU, runs all test groups and executes smoke, full and review in order. Use the numbered requests for commands, limits and reporting. Keep CPU verification, selection, simulation, scoring and review separate from timed GPU work when interpreting cost.
