# Causal Spectrum · CPU experiments 106–125, 127, 130 and 133–138

[Project goals](../GOALS.md) · [Scaling proposal](PLANNING-SCALE.md) · [126 GPU results](../results/126-inquiry/report.md) · [128 results](../results/128-hybrid/report.md) · [129 results](../results/129-rank/report.md) · [130 CPU results](../results/130-forest/report.md) · [131 results](../results/131-bridge/report.md) · [132 results](../results/132-cross/report.md) · [133 CPU results](../results/133-influence/report.md) · [134 CPU results](../results/134-adaptive/report.md) · [135 CPU results](../results/135-exceptions/report.md) · [136 CPU results](../results/136-selector/report.md) · [137 CPU results](../results/137-allocation/report.md) · [138 CPU results](../results/138-value/report.md)

**[Resume at milestone 5](../ROADMAP.md#where-we-are) · One multimodal predictive world model.** [Chess in the dark](RAIL.md) extended the [trained chess model](ECHO.md) with simulated sight and sound. It [recovered 231/256 eight-turn gaps](../results/spectrum/rail/report.md) before the camera returned. Keep the [contextual selector comparison](RAIL-CHOICE.md), promotion ambiguity, shifted microphones and decoy failures visible. Train from scratch with [contextual equivalence](../docs/context.md), bits and integers, without floating point, gradients, backpropagation or transformers. The [old player](BOARD.md) remains an external comparison.

**[Previous demonstrations and checks](../ROADMAP.md#the-next-build-in-order).** [One controller, two worlds](BRIDGE.md) now shares a learned action reliability predictor across a double pendulum and four lamps. On timing learned only from the other machine, it reached [148/512 swings and 14,468/16,384 light goals](../results/spectrum/bridge/report.md) versus 6 and 13,229 with repeated local practice. Keep the familiar-pattern regressions and the all-local control. The [camera and audio controller](AV.md) now balances the same rig using pixels and stereo with reliable wiring. In the [blackout study](../results/spectrum/av/report.md) it held 256/256 through a 0.4-second outage and shove, 0/256 muted and 48/256 with stereo at 0.8 seconds. [Gravity Lab](GRAVITY.md) now detects a hidden reversal in a median 140 ms and recalls normal gravity in 260 ms with the camera on. The protected normal model [held 128/128 after adaptation](../results/spectrum/gravity/report.md), with 0/128 for frozen feedback. [Diagnostic Lab](IDENTIFY.md) recovered all seven lost drag holds and [identified and controlled 192/192 new changes](../results/spectrum/identify/report.md) versus 190 clean passes with fixed taps and 154 without probing. All three new variants held every fresh trial. The selected movements retained all 128 original gravity successes with slower detection and recall. [Listening Lab](LISTEN.md) adapted to moved microphones and changed tip weights. It [held 183/192 real shoves and 191/192 separate speaker fakes](../results/spectrum/listen/report.md). Only 3/192 exact replays held. Returning to the original setup gave 42/256 holds immediately and 256/256 after 12 visible examples per session. Preserve [sharing](../results/spectrum/share/report.md), [repair](../results/spectrum/repair/report.md), [opponent recall](OPPONENTS.md) and the [CPU comparison](../results/spectrum/duel/report.md) at 30/32 versus 32/32. [Capability plan](../ROADMAP.md#capabilities-to-train)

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
| [116 · What to observe](../results/116-observe/report.md) | Separate hidden choices from spatial guesses and choose one board using modular projections and binary equations | 96/96 primary paths against 4/96 uniform and 90/96 fixed command. Missed the required gain over fixed. Proved one board insufficient on 24/24 coupled layouts. |
| [117 · Connected choices](../results/117-groups/report.md) | Infer signed components from measurements and select independent representatives for a second board | 88/96 primary paths against 0/96 after 116 and 32/96 probing every unresolved site. Missed one grouping check. |
| [118 · Two planned boards](../results/118-pair/report.md) | Plan both observations before either answer and use the learned routes to choose commands for a goal | 48/48 shuffled paths against 2/48 for 117. Certified 167/168 maps and reached 669/672 goals. One unsupported world caused three missed checks. |
| [119 · Counterfactual tests](../results/119-counter/report.md) | Seek hidden alternatives after perfect replay and estimate the effects of unknown future commands | 72/72 maps and 144/144 paths. Reached 46/72 long goals against 9/72 for a wider search. Passed all ten checks. |
| [120 · Planning horizons](../results/120-horizons/report.md) | Learn how to weight cells and regions, and keep extra plans early under equal budgets | Missed all three primary gains. A separate log-loss rule reached 42/72 at 32 steps against 35/72 for 119. |
| [121 · Ranking disagreement](../results/121-disagreement/report.md) | Replicate log loss and reserve slots for alternatives on disputed choices | Passed. Log loss reached 165/240 long goals against 133/240. Reserving one or two slots reached 154 and 144. |
| [122 · Separate planner training](../results/122-retain/report.md) | Fit a second ranking on discarded and retained choices and attach it behind a forecast check | Kept all 404 successes and added three. A time-based floor tied the result. Missed the three required gains. |
| [123 · Completed plans](../results/123-outcomes/report.md) | Learn when to make one change from paired completions | Kept 395 and added four. Tied step seven on long goals. The 122 retry added eight overall. Missed all five required gains. |
| [124 · Extra protection](../results/124-guard/report.md) | Time a retry from the first search and keep a child of each new candidate | Solved 389/480 against 384 for log and 392 for the 122 retry. All 28 incorrect forecasts came from one unresolved map. |
| [125 · Witness](../results/125-witness/report.md) | Choose a separating site and both probes before observing either reply | On 24 targeted worlds, recovered all links and 48 paths and reached 24 goals, against one goal after shuffling. Abstained on all 24 stress cases. |
| [127 · Shared site](../results/127-anchor/report.md) | Create a witness under both commands, prove when a third board is necessary | Two boards sufficed on 31/32 primary layouts. With the third-board fallback, exact on 96 maps and 192 paths. Log reached 93 goals and 122 reached 95. |
| [130 · Readable forests](../results/130-forest/report.md) | Find the best six-grain placement per line under the full 127 theorem | Passed. Reduced 16-step cell errors by 16.0% and 19.1% against single-parity placement using the same integer model. |
| [133 · Forecast influence](../results/133-influence/report.md) | Weight uncertainty by the time remaining when a direction first changes a simulated board | Passed. Measuring directions with high combined scores saved 12.19 and 9.87 errors per world despite leaving more directions wrong. |
| [134 · Adaptive observation](../results/134-adaptive/report.md) | Switch priorities when the observed directions share one relationship | Passed. Matched uncertainty's perfect familiar paths and gained 68 net over always using influence. Only 389 of 2,048 single exceptions were visible initially. |
| [135 · Local exceptions](../results/135-exceptions/report.md) | Use pair counts and a spatial test after the same observation as 134 | Missed the patch cap. Single-exception perfect paths rose from 687 to 1,232, with identical readings. |
| [136 · Learned choice](../results/136-selector/report.md) | Train on paired forecast costs and choose between 134 and 135 before the private future | Caught 4 of 522 fallback losses on scattered worlds and 30 of 126 on new shapes. The main test missed. |
| [137 · Allocating observations](../results/137-allocation/report.md) | Compare the frozen 136 ranking with six rules and expected random spending | Passed all seven mixed checks and only the random comparison within families. |
| [138 · Value of a second sign](../results/138-value/report.md) | Fit the 136 ranking again with direct and partner gains on the proposed board | Small improvements over 136 missed the 1% target in both settings. The joint score on its own led the new fit in five of six single-family streams. |

Experiments 106–113 and 115 passed their own criteria. Experiment 114 missed its direction recovery threshold. The previous [101–105 handoff](SCOPE.md) explains how the graph first asks for command and current state. A full rerun of 106–110 reproduced all five result digests before the new experiments.

### What happened to 106

Both misses occurred in world 20600003. In one group all 46 training examples showed a grain moving into an empty cell. The current cell and its actual destination tied for the highest score. The stored route chose the current cell by index. The [diagnostic replay](../results/106-bands/audit.md) changed the tie rule to prefer another equally scoring input. Just one entry changed and the original graphs then achieved 48/48. This was an exploratory change after scoring. The official result stays at 46/48.

### What the system learned and what it was given

Experiments 111–125 and 127 load exactly the [110 graph](../results/110-probes/summary.json). Its 74 bytes exclude the routing program, interpreter, probe search and per-layout link tables. The router supplies the current and destination states, command and capped proposal counts. The graph predicts the next state. The simulator generates observations and scores forecasts. It is never called by the forecast loop.

In 112 and 113 each world has its own directions. The learner intersects the positions of observed arrivals across repeated departures from each origin. A single surviving displacement certifies a direction under fixed links and complete observations inside the window. The planner then colors the board using those directions. It separates potential destinations, so even a failure to move can identify a link. On each target layout, the model compares the observed departures and arrivals with the graph's predictions under each possible direction.

For three distinct directions in this window on the 48 × 48 torus, [113's proof and finite check](../results/113-buckets/report.md) give the minimum for schedules that cover every source and keep candidate destinations disjoint. Three boards suffice for 542,208 triples. The other 234,008 require four. The count assumes the directions are known correctly. The separate stress test used every one of the 312 costliest triples from 112. Including source observations, calibration there fell from 24 to 12 transitions per command.

### What 114 learned about missing evidence

With a grain present, a departure and a new arrival at its destination must coincide. The [learner](scope_questions.py) uses both movement and stillness to rule out directions. If a site rules out every known direction, isolating its grain reveals a new one. In 72 rare-material worlds, the active model reached 112/144 exact paths against 26/144 for random queries at equal cost. In 24 ordinary control worlds it asked no extra questions. The [record](../results/114-inquiry/summary.json) preserves the failed decision.

Seventeen of 18 silent misses occurred when the material appeared on a single source site. In five missed cases more than one displacement could exactly reproduce the source data even given every other rule and the true layout. A separate [post-score check](ambiguity114.py) replayed the four target calibration boards with the decoded map and frozen graph. This exposed discrepancies in all 18 incomplete sets and none of the 174 complete ones. This check detected an inconsistency after calibration. It did not repair the scored predictions.

### What 115 repaired

The [repair learner](scope_consistency.py) checked replay errors against the known destinations of each origin. When observations ruled out every known direction, it could isolate that grain. If only a stationary grain looked suspicious, an unknown rival could also explain the failure. The learner used at most one isolated query per command across source and target combined. It never redesigned the four original target boards after seeing the answer.

To rebuild a map it counted possible and required senders at each destination. It also assumed both commands partition the sites into the same material classes, up to an unknown permutation. Solving the commands together repaired all 12,109 wrong primary links. The selective policy inferred all 14 missed primary direction sets without a target query. Across the four scored groups it used 26 target probes against 86 for the active policy. Both predicted 288/288 exact paths. The [full report](../results/115-repair/report.md) separates the conditions and controls.

The [development pilot](../results/115-repair/pilot.json) exposed a limitation. In one world, 188 sites could each take two different labels without changing the observations for either command. Both held-out paths failed despite perfect calibration replay. The [counterexample](../results/115-repair/ambiguity.json) allows arbitrary shared label maps. The scored sample did not contain this same ambiguity.

### What 116 could distinguish

The [learner](scope_measure.py) detected 9,327 independently hidden choices in 48 fresh primary worlds. The original panels contained no further evidence to resolve them. Spatial interpolation cut wrong links from 9,410 to 554 while leaving every guess provisional. One planned observation per world resolved all of them. Choosing the command gained 6.25 percentage points in exact paths over fixed command 0, short of the required 7.06 points (twice the paired standard error). The [frozen study](../results/116-observe/protocol.md) therefore missed.

All 616 remaining planned link errors were in 24 coupled worlds. None were marked certain. The [proof and independent check](../results/116-observe/math.md) distinguish 9,483 unresolved sites from 8,467 independent choices after the new boards. The analysis assumes arbitrary shared label maps with the inferred directions.

### What 117 could measure together

The [planner](scope_represent.py) found 17,238 free groups across 19,199 primary sites after 116. One more board per world resolved 18,051 sites using 16,091 grains. The [proof](../results/117-groups/math.md) gives the maximum arrival rank for the supported geometry when search finishes uncapped. No incorrect link was marked certain. With spatial structure removed, 267 choices survived and all 48 shuffled paths had errors.

The frozen eligibility rule missed a four-site cycle that was already present during calibration in world 21700032. The [post-score check](early117.py) recognized the cycle directly and recovered the map with 776 grains instead of 779. The official miss remains recorded.

### What 118 could guarantee in advance

The [planner](scope_coloring.py) measured one representative per free group. When representatives share two possible moves, their difference gives a [two-color construction](../results/118-pair/math.md) that separates competing origins across two reset boards. All 72 coupled and shuffled maps were certified in advance and recovered exactly. With the same placements randomly reassigned to boards, none were certified. In 11 ring worlds early grouping saved a total of 81 grains.

The [goal task](pair_challenge.py) asked for an eight-command sequence to reach a target from a new start. Both 117 and 118 reached 669/672 goals. Exact endpoints across the full menu improved from 35,755/43,008 to 42,753/43,008. The goal score alone obscured that difference.

All 838 incorrect links occurred in world 21800100. Two directions replayed the four calibration panels on one command perfectly. The model never sought the third. A [post-score diagnostic](omission118.py) reused pairs of observed source moves to narrow the target to 11 compatible maps. One isolated grain distinguished them all. This assumes the pairing persists across source and target. The frozen miss stands.

### Why 119 questioned a correct prediction

The [learner](scope_alternatives.py) found 23 explanations that replayed the original measurements in each of 48 stress worlds. It predicted the possible answers to a new observation and used source evidence to choose between equally informative questions. One or two grains resolved every case. Treating the source pairing as certain instead introduced 9,318 falsely certified links when it changed. The development pilot missed the grain-saving threshold. The fresh score passed.

The [planner](scope_flow.py) ranked eight prefixes using a mean-field approximation to the rest of each plan. It reached 46/72 goals at 24 steps with 350 exact transitions and 3,662 approximate updates per goal. All 72 chosen outcomes were predicted correctly. [Search traces](../results/119-counter/trace.json) show where the successful sequence fell out of consideration. The [exploratory timescale test](timescales119.py) measures which spatial details preserve the effect of the first action over 1–64 steps.

### What improved search in 120

The [training procedure](weights120.py) recovered 119's previous observations. It used typical forecast error and the ability to tell two interventions apart to weight individual cells, 4 × 4 and 12 × 12 squares. The fit put at least 96.47% of the normalized weight on cells. On 144 fresh 24- and 32-step goals, 119 reached 91, learned weights reached 90, early widening 88 and both together 86. Widening preserved five extra 32-step solutions through step ten on balance. The advantage disappeared by step 16.

The [planner](scope_beam.py) also tested marginal log loss, which penalizes confidently predicting the wrong occupancy. It reached 100/144 at the original width and correctly predicted all its chosen endpoints. The [first-loss replay](../results/120-horizons/choices.json) found 25 of 53 discarded solutions would have survived that particular ranking under log loss. In the reverse direction squared error would have kept seven of 44 dropped by log loss. These are single-decision comparisons.

### What held up in 121

In [121](../results/121-disagreement/report.md) log loss preserved every long success of squared error and added 32. On 120 new worlds the paired gain was 13.33 percentage points with a standard error of 2.42. Both methods retained eight options. The learned graph predicted all 2,400 chosen endpoints exactly across five policies. The approximate scores of **unfinished** plans still led the search astray.

[Giving the right prefix back once](../results/121-disagreement/correction.json) after the first loss recovered 14/27 misses at 24 steps and 5/48 at 32. Of the 56 that lost it again, 46 did so immediately. This replay used the answer key. The [calibration study](../results/121-disagreement/calibration.json) also found overconfidence in very small positive probabilities at long horizons.

### What transferred in 122

The [independently fitted ranking](../results/122-retain/math.md) uses 32 coefficients. It trains on 16- and 24-step examples from 80 of 121's worlds, excluding merged and shuffled cases. On 120 fresh worlds, replacing log loss cost 16 long successes and gained three. The [protected interface](scope_retain.py) keeps the original plan when it predicts a perfect result and otherwise chooses the lower predicted error after a second search. That preserved 404/404 fresh successes and reached 407/480. The three extra successes cost 76 additional searches. A fixed horizon-dependent probability floor also reached 407.

The [regression check](../results/122-retain/legacy.json) reproduced every decision in 401 previously solved searches from 121. The [retention audit](../results/122-retain/retention.json) preserved the measurements, exact forecasts and original log policy on new tasks. Among the five single searches, only the full ranking solved the [32-step goal in 22200096](../results/122-retain/cases.json). It rescued the generating sequence twice. Removing the two coefficients for the log cutoff removed all three gains and restored 15 of 16 lost long goals. At step eight, the original ranking gap predicted future success better numerically than the new score. Neither a general advantage from rejected examples nor a new warning ability was established.

### When to change a plan in 123

The [trainer](train123.py) compared both sides of 1,344 decisions on 84 previous misses. Changing four slots once could solve 23 of those goals. An [integer stopping rule](../results/123-outcomes/math.md) fitted to terminal outcomes determined when to spend that change. An independent rational calculation matched all 1,344 threshold decisions. The underlying projections and losses still use floating point.

On 120 fresh worlds [123](../results/123-outcomes/report.md) reached 399/480 goals with protection against 395 for log alone and 403 for the earlier 122 retry. It reached 162/240 long goals, tying the fixed step-seven change. On four of five direct long rescues the generating prefix was lost again immediately. The original log gap at step eight remained a better early warning. Keep 122 available. Its [407 prior successes](../results/123-outcomes/legacy.json) reproduced with that retry selected. Replacing it missed its three previous additions.

### What one extra step changed in 124

[124](../results/124-guard/report.md) used the first search's score gaps, parent counts and predicted error to time a second search. The [timing model](../results/124-guard/math.md) learned from completed outcomes at all 16 intervention times on 84 historical misses. On 120 fresh worlds it retained all 384 log successes and added five. The 122 retry added eight at equal work. On the 86 long retries, protection displaced six correct prefixes and kept one additional prefix alive for the next decision. It added one long success by changing which other prefixes competed. None of the six required gains cleared the threshold. All previous 122 and 123 choices reproduced.

All 28 incorrect endpoint forecasts came from world 22400028. Two alignments survived. Under the inferred displacement sets and arbitrary shared target maps, the [post-score certificate](../results/124-guard/alignment.md) showed that 1,440 independent choices and one alignment bit were unresolved. Two additional reset boards with 1,441 grains recovered every link and both paths. The original planner then solved all four goals. Both costs were minimal under the stated assumptions. Keep the scored misses and the diagnostic separate.

### What carried over from 124 to 125

In [125](../results/125-witness/report.md) the learner detected both surviving alignments without a source-pairing hint. All three two-board schedules identified the global alignment. Only the planned stripes recovered every local direction. No falsely certified links were found. Twelve previously solvable layouts incurred zero follow-ups. On 24 harder cases the construction abstained. The aggregate score including controls was 36/60 exact maps, 72/120 exact paths and 35/60 goals.

### RTX 4090 training · 126

[126](../results/126-inquiry/report.md) finished in 1,365 seconds including evaluation. The 102.9M spatial model beat the 99.4M transformer, random choice and no extra question on both streams. It passed eight of ten comparisons. On regional worlds it tied coverage within the uncertainty of the estimate and lost to the 7.1M spatial model. The [unrounded record](../results/126-inquiry/summary.json) gives one exact regional board pair and zero complete paths for large active across 4,096 worlds. This supervised 12 × 12 task retains the 110 graph. All three exports stay on the owner's machine.

### Creating a witness in 127

[127](../results/127-anchor/report.md) measured one free origin twice and the other free origins once. A [graph test](../results/127-anchor/math.md) determined whether the boards would reveal every binary choice. Both versions of each layout shared the same calibration and questions. Among 32 fresh primary layouts, two boards sufficed for 31. The remaining layout and 16 stress layouts required three for guaranteed identification at the minimum grain budget. No search reached its cap. The [two methods can be used together](observe127.py). In the historical rerun the twelve 125 blind layouts gained 24 exact paths. All 48 other cases kept their decisions.

The [post-score diagnostic](../results/127-anchor/misses.json) traced the three log misses to steps four and five. Keeping 16 candidates instead of eight recovered all three with 75.2% more board updates per goal. The scored result stays at 93/96. Test whether spending extra work early can improve planning under matched budgets on fresh layouts.

### Combining 126 and 127 in 128

[128](../results/128-hybrid/report.md) passed all six primary motion comparisons using one 36-grain observation. The original large model got 363 familiar and zero regional paths right. The hybrid got 3,215 and 3,198 out of 4,096. The supplied 26-mask family covered both test streams. [Numerical results](../results/128-hybrid/summary.json) show that the count and uncertainty designs each certified about 261 regional directions. Holding the decoder fixed, choosing the uncertain links increased exact paths from 1,525 to 3,198. The untrained neighbor vote on the same learned placement reached 2,997. The [illustrated practice check](PRACTICE128.md) used no weights.

### Learning to choose an experiment in 129

[129](RANK129.md) moves to 24 × 24 worlds, irregular boundaries and 16-step self-fed forecasts. It uses the forest theorem from 127 and the variance baseline from 128. All 32 candidates measure exactly 144 new directions. A second network learns to rank these alternatives by downstream errors under a common frozen decoder. No list of possible regions is provided. In the [final test](../results/129-rank/report.md) the learned ranker avoided 4.02 ± 0.54 errors per familiar world versus variance but added 2.12 ± 0.52 on transfer. Both were better than count and random on average. The 1% check was secondary.

The twelve mixed cases from 125 still pose a separate question. Candidate pairs there can vary by site. The 128 proof assumes two fixed shifts per command.

### Expanding the placements in 130

The [four-state optimizer](forest130.py) maximizes summed uncertainty among all universally readable placements on a 24-cell cyclic line. [The proof](../results/130-forest/math.md) permits some adjacent grains. The [fitted direction tables](../results/130-forest/model.u16) combine two local direction estimates with their XOR. Every policy received 144 new directions. All four primary gains held on 16,384 fresh worlds. This is a CPU comparison against selection rules with a common decoder. Use the [130 reproduction commands](../results/130-forest/protocol.md) separately from the older suites below.

The [post-score check](../results/130-forest/diagnostic.json) found 1,472 perfect paths on 2,054 globally paired worlds, zero on 6,138 smooth regional worlds and two on 8,192 Voronoi worlds. In the smooth group 5,880 forecasts failed at the first step. A useful next test is to infer the spatial pairing field from sparse witnesses, keeping the single extra board and the 16-step endpoint checks.

### Frozen model comparison in 131

The [131 run](../results/131-bridge/report.md) kept the 129 weights frozen and paired the decoder with the 130 optimizer. Compared with the ranker, the hybrid reduced mean 16-step error by 38.0% on familiar and 24.3% on transfer worlds. All eight primary comparisons passed. The variance menu and parity controls had identical error totals. The 4090 job took 358 seconds.

On transfer, neural placement saved 131.4 errors per world with neural completion and added 54.7 with integer completion. Their interaction was 186.1 ± 1.7 errors. Only 631 of 16,384 transfer forecasts were perfect. This experiment compared two very different models, one fit each.

### Five initializations in 132

[132](../results/132-cross/report.md) used the same training examples for five independent initializations. All five decoders beat their parity controls and the integer table on both streams. The main test missed. Having each decoder choose its own board saved 0.034 ± 0.067 errors on familiar worlds and 0.661 ± 0.106 on transfer. The five designers typically shared 138 of 144 readings. On transfer, which decoder completed the map mattered much more than which neural model chose the board. See the [crossed comparisons](../results/132-cross/report.md#pooling-and-neuraltable-crossings) and [protocol](CROSS132.md).

### Forecast influence in 133

A [single reversal](../results/133-influence/pivotal.svg) changes the next board exactly when the command uses an occupied site with a free neighboring landing. [The CPU implementation](influence133.py) evaluates 32 imagined futures in parallel using integer bits. Among directions matched on estimated uncertainty, forcing a mistake at the high time score cost 2.38× and 2.55× as many forecast errors as at the low score. See the [damage curves](../results/133-influence/damage.svg) and [133 replay commands](../results/133-influence/protocol.md#reproduce).

Using these scores to design one extra observation hurt the first two steps on average. Cumulative errors improved from step 4 on familiar worlds and step 5 on transfer. The follow-up tested a switch based on observed evidence.

### Switching priorities in 134

The [switch](adapt134.py) uses only sites observed under both commands. If at least 16 sites agree unanimously on whether the signs match, use uncertainty alone. Otherwise weight by influence. In the two main streams this separated all 2,075 globally paired worlds from all 14,309 worlds with regional variation. The minimum number of paired sites was 80. The study therefore gives little information about the threshold of 16.

In [the single-exception diagnostic](../results/134-adaptive/report.md#stress-test--one-exceptional-site), 1,659 of 2,048 uniformly placed exceptions went unseen before the extra observation. A new contradiction turned off the table's global inference in 272 cases. The next study kept this question fixed and changed how the model combined the evidence. See the [illustration](../results/134-adaptive/coverage.svg) and [replay instructions](../results/134-adaptive/protocol.md#reproduce).

### General rules and exceptions in 135

[135](../results/135-exceptions/protocol.md) compared six completions of the same five observations. When the extra board first exposed a lone exception, errors fell from 286.57 to 30.55 per world and perfect paths increased from 16 to 397 on those 578 worlds. There was no change when the exception stayed hidden.

The [graph test](geometry135.py) counted nearby pairs of minority witnesses. [Matched practice boards](../results/135-exceptions/clusters.svg) illustrate how the same exception count can give different amounts of spatial evidence. Applying a global default outside a detected cluster hurt forecasts. The [secondary fallback](../results/135-exceptions/report.md#why-the-patch-test-failed) kept 134 on the whole board whenever a cluster was detected. Its performance on new geometries is open. See the [replay instructions](../results/135-exceptions/protocol.md#practice-and-replay).

### Learning when to switch in 136

The [136 selector](../results/136-selector/model.json) learned from 5,008 differing maps among 8,192 training worlds. It used disagreement between candidate maps, [withheld public readings](holdout136.py) and [133's simulated influence](influence133.py). The original decoder and fallback differed on only 158 of 4,096 new-shape worlds. A perfect after-the-fact choice could save just 0.524 errors per world over 134 there. On scattered worlds the maps differed in 4,025 cases, but the learned selector saved 212 errors and added 1,302.

The [observation allocation check](../results/136-selector/report.md#which-worlds-most-need-an-observation) used the same budget as its random control. Study 137 tested this choice against mathematical rules on fresh cohorts. See the [136 training and verification commands](../results/136-selector/protocol.md#freeze-and-verification).

### Allocating the fifth observation in 137

[137](../results/137-allocation/report.md) fixed a budget of 8, 16 or 24 boards per 32 worlds. The learned ranking reduced errors compared with disagreement by 0.85 ± 0.52 within families and 24.96 ± 1.64 in mixed groups. At 16 in mixed groups it selected only 6 of 678 scattered worlds. Disagreement selected 330. The learner produced 98 perfect paths against 281 despite lowering total error.

See [all 14 comparisons](../results/137-allocation/comparison.svg), [replay commands](../results/137-allocation/protocol.md#reproduction) and [checks from the saved totals](check137.py).

### What a reading reveals about its partner in 138

The [new features](value138.py) estimate expected sign corrections using four integer masses per measured site. Adding partner gain and the joint score to a direct-only extension saved 2.031 ± 0.247 errors per world within families and 0.470 ± 0.521 in mixed groups. Only the first gain exceeded two paired standard errors. Against the joint score alone, the full fit saved 18.40 errors on familiar worlds and lost 2.52 averaged over the other five families. It saved 10.33 in groups that mixed families. See the [reweighting calculation](balance138.py) and [verification commands](../results/138-value/protocol.md#data-and-verification).

The parked allocation proposal would compare choosing once per group between the joint score and the augmented fit with each fixed ranking. Use public evidence such as how often the two commands show a unanimous relationship. Vary the mix on fresh seeds, without providing family labels. Check perfect paths as well as mean error. The [12.07% crossing](../results/138-value/report.md#how-much-depends-on-the-family-mix) describes reweighted whole groups and cannot select a policy for individual mixed groups.

## Reproduce and verify

Use Python 3.12.16 and NumPy 2.3.5 from the project root. The seventeen test commands cover 346 tests. Each numbered audit checks the saved evidence and decision. Studies 111–125 and 127 regenerate the calibrations and forecasts. Verification of 114, 116, 117, 118 and 120 should reproduce missed decisions. The 115, 119, 120, 121, 122, 123, 124 and 125 pilots also missed. On Linux, 120–125 and 127 can compile the optional CPU kernel with GCC. The NumPy reference runs when compilation is unavailable.

~~~sh
python -m unittest discover -s binary -p 'test_scope*.py'
python -m unittest discover -s binary -p 'test_stencil_world.py'
python -m unittest discover -s binary -p 'test_replay11[6789].py'
python -m unittest discover -s binary -p 'test_dimensions116.py'
python -m unittest discover -s binary -p 'test_early117.py'
python -m unittest discover -s binary -p 'test_pair_challenge.py'
python -m unittest discover -s binary -p 'test_check_goals118.py'
python -m unittest discover -s binary -p 'test_certify118.py'
python -m unittest discover -s binary -p 'test_omission118.py'
python -m unittest discover -s binary -p 'test_timescales119.py'
python -m unittest discover -s binary -p 'test_*120.py'
python -m unittest discover -s binary -p 'test_*121.py'
python -m unittest discover -s binary -p 'test_*122.py'
python -m unittest discover -s binary -p 'test_*123.py'
python -m unittest discover -s binary -p 'test_*124.py'
python -m unittest discover -s binary -p 'test_*125.py'
python -m unittest discover -s binary -p 'test_*127.py'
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
python binary/scope_run.py results/116-observe --pilot --audit
python binary/scope_run.py results/116-observe --audit
python binary/replay116.py
python binary/dimensions116.py
python binary/scope_run.py results/117-groups --pilot --audit
python binary/scope_run.py results/117-groups --audit
python binary/replay117.py
python binary/early117.py
python binary/limits117.py
python binary/scope_run.py results/118-pair --pilot --audit
python binary/scope_run.py results/118-pair --audit
python binary/replay118.py
python binary/check_goals118.py
python binary/certify118.py
python binary/omission118.py
python binary/illustrate118.py
python binary/scope_run.py results/119-counter --pilot --audit
python binary/scope_run.py results/119-counter --audit
python binary/replay119.py
python binary/trace119.py
python binary/timescales119.py
python binary/plot119.py
python binary/weights120.py | cmp - results/120-horizons/weights.json
python binary/scope_run.py results/120-horizons --pilot --audit
python binary/scope_run.py results/120-horizons --audit
python binary/replay120.py
python binary/choices120.py
python binary/plot120.py
python binary/calibration121.py | cmp - results/121-disagreement/calibration.json
python binary/scope_run.py results/121-disagreement --pilot --audit
python binary/scope_run.py results/121-disagreement --audit
python binary/replay121.py | cmp - results/121-disagreement/replay.json
python binary/correction121.py | cmp - results/121-disagreement/correction.json
python binary/plot121.py
OPENBLAS_NUM_THREADS=1 python binary/train122.py | cmp - results/122-retain/model.json
python binary/scope_run.py results/122-retain --pilot --audit
python binary/scope_run.py results/122-retain --audit
python binary/replay122.py | cmp - results/122-retain/replay.json
python binary/retention122.py | cmp - results/122-retain/retention.json
python binary/legacy122.py | cmp - results/122-retain/legacy.json
python binary/warning122.py | cmp - results/122-retain/warning.json
python binary/boundary122.py | cmp - results/122-retain/boundary.json
python binary/case122.py | cmp - results/122-retain/cases.json
python binary/plot122.py
python binary/train123.py | cmp - results/123-outcomes/model.json
python binary/precision123.py | cmp - results/123-outcomes/precision.json
python binary/scope_run.py results/123-outcomes --pilot --audit
python binary/scope_run.py results/123-outcomes --audit
python binary/replay123.py --pilot | cmp - results/123-outcomes/pilot-replay.json
python binary/replay123.py | cmp - results/123-outcomes/replay.json
python binary/legacy123.py | cmp - results/123-outcomes/legacy.json
python binary/timing123.py | cmp - results/123-outcomes/timing.json
python binary/plot123.py | cmp - results/123-outcomes/comparison.svg
python binary/collect124.py | cmp - results/124-guard/training.json
python binary/train124.py | cmp - results/124-guard/model.json
python binary/scope_run.py results/124-guard --pilot --audit
python binary/scope_run.py results/124-guard --audit
python binary/replay124.py --pilot | cmp - results/124-guard/pilot-replay.json
python binary/replay124.py | cmp - results/124-guard/replay.json
python binary/legacy124.py | cmp - results/124-guard/legacy.json
python binary/precision124.py | cmp - results/124-guard/precision.json
python binary/alignment124.py | cmp - results/124-guard/alignment.json
python binary/diagnose124.py | cmp - results/124-guard/diagnosis.json
python binary/plot124.py | cmp - results/124-guard/comparison.svg
python binary/scope_run.py results/125-witness --pilot --audit
python binary/scope_run.py results/125-witness --audit
python binary/replay125.py | cmp - results/125-witness/replay.json
python binary/plot125.py | cmp - results/125-witness/boards.svg
python binary/scope_run.py results/127-anchor --pilot --audit
python binary/scope_run.py results/127-anchor --audit
python binary/theorem127.py
python binary/catalog127.py | cmp - results/127-anchor/catalog.json
python binary/legacy127.py | cmp - results/127-anchor/legacy.json
python binary/replay127.py --pilot
python binary/replay127.py | cmp - results/127-anchor/replay.json
python binary/misses127.py | cmp - results/127-anchor/misses.json
python binary/plot127.py | cmp - results/127-anchor/boards.svg
~~~

To rerun a study from its seed, use a new destination such as `python binary/scope_run.py runs/127-anchor`. Add `--pilot` for smaller development runs. The runner refuses to overwrite records. Full starting seeds run from 20600000 to 22500000 in steps of 100000 for 106–125. Experiment 127 starts at 22700000. Timings include overlapping CPU work.

An exact path requires every cell right at every step. Motion IoU counts correctly predicted changes divided by the union of actual and predicted changes, requiring both endpoints to match. For crossing and collision events, all involved sources and the destination must match before and after the move. The two complementary paths per world are dependent. Paired comparisons use worlds as the units through 125 and whole layouts with both pairings averaged in 127. Require mean gains above two paired standard errors where specified.
