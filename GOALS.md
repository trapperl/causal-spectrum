# Causal Spectrum · Project goals

Build a world model that can run on an ordinary computer, learn from experience, and share what it discovers. We want it to notice when several explanations fit the same evidence, choose an observation that separates them, and use the answer to make better decisions.

[Build order and acceptance tests](ROADMAP.md) · [Run the local prototype](binary/SPECTRUM.md)

## Our three priorities

| Goal | What would count as progress |
|---|---|
| **1. Outperform transformers.** | Beat strong transformer baselines on fresh tasks with the same information and comparable resources. Start with prediction and planning, then test whether the advantage carries across tasks and domains. State exactly where each model wins. |
| **2. Eliminate floating-point arithmetic.** | Learn, update memory, predict, rank alternatives and plan using bits, integers or fixed-point arithmetic. Audit each stage, including table construction. Measure any loss of accuracy and check for overflow. Track floating point used only for reporting separately. |
| **3. Match transformer performance on ordinary RAM.** | Run the complete model on a consumer CPU using system RAM, with no dedicated GPU required. Match a transformer on task quality and response time. Publish the hardware, peak RAM, throughput and latency so another person can reproduce the comparison. |

The [first matched CPU planning comparison](results/spectrum/duel/report.md) holds the learned physics, search tools and budget fixed. It compares Causal Spectrum's integer rule for keeping candidate paths with a trained transformer that ranks the same kind of candidates. Broader claims need new tasks and independent architectures.

## Abilities worth building

### 4. Keep learning without forgetting

Learn a new rule while running. When an old situation returns, recall the right rule without relearning it. Track how much memory each addition costs and rerun the earlier tests after every update.

### 5. Install and combine skills independently

Train a capability separately, load it into a running model, and remove it again. Try modules for mathematics, mechanical reasoning, navigation, language and scientific reasoning. Check whether old abilities survive and whether a combination solves problems that none of the individual modules could solve under the same total budget.

### 6. Recognize what is missing

Distinguish what the model observed, what it can deduce, what needs another observation and what the available evidence cannot resolve. Even after perfect predictions, look for alternative explanations. Choose a test that resolves several connected unknowns at once, or explain why the available tests cannot distinguish them.

### 7. Discover how an unfamiliar world works

Give the model a world whose laws are hidden. Let it form competing hypotheses, design experiments, revise its explanation and look for conserved quantities. Ask it to predict the effects of an intervention it has never seen. Record which assumptions we supplied and which relationships it discovered.

### 8. Decide how long to think

Give a useful answer quickly, improve it as more time becomes available and learn when further search is unlikely to help. Measure quality across time budgets, from milliseconds to minutes. Separately test predictions at short, medium and long horizons. A model may have to look far ahead even when it must answer quickly.

### 9. Share discoveries between models

Let two independently trained models exchange a compact rule or skill without sending their entire training histories. Have the recipient test the discovery, identify where it applies and investigate conflicts with existing knowledge. The long-term aim is for people running local copies to benefit from each other's discoveries.

### 10. Discover better mathematics

Let the model propose its own shortcuts for prediction, inference or planning. Compare each shortcut with a trusted calculation, search for counterexamples and measure the work saved. Keep a record of the conditions under which it works. Distinguish shortcuts the model discovered from mathematics we programmed into it.

### 11. Make the whole system efficient and inspectable

Compress learned knowledge, update only the parts that need to change and make decisions reproducible. Count the full cost of the graph, link tables, skill modules, memory, interpreter and search workspace. Track time, peak RAM and energy where measurable. Preserve enough evidence to replay a decision and explain why it changed.

## Where the evidence stands

The three headline goals remain open. The current results come from controlled tasks. They give us concrete starting points for the next tests.

| What we have seen | What remains open |
|---|---|
| [CPU comparison](results/spectrum/duel/report.md) on 32 new worlds. The integer planner reached 30 goals and a trained transformer in the same planner reached 32 across all three starts. The integer version used 35.3% less CPU time than the primary transformer run. | Goals 1–3, 8 and 11. Accuracy was inconclusive at p = 0.50. Both used about 39 MiB of process RAM on this run. The [arithmetic check](results/spectrum/duel/arithmetic.md) found one changed initial route in four development cases and no changed final route. |
| [Self-play](binary/PRACTICE-CHESS.md) improved White from 90 to 143 mates and Black from 62 to 97 defenses on 152 additional rook endings, each against the starting opponent. | Goals 4–6. After resuming from 512 to 4,096 episodes White fell to 136 against the original defender. A moving opponent can mask the loss of an old skill. |
| [Rook practice](binary/PRACTICE-CHESS.md) improved from 88 to 158 mates on 160 held-out positions. Reusing the same memory with another opponent cut the score from 54 to 25. A separate memory reached 159 and preserved the earlier games. | Goals 4–6 and 9. This specialized player knows the rules and gets opponent identity in fixed-defender practice. It does not automatically recognize the switch or share weights with the 32-step planner. |
| [Pendulum lab](binary/BODY.md) combined vision, stereo impacts, byte captions, image prediction and control. With ten images hidden after a push, 64/64 trials regained balance by four seconds with stereo, 25/64 without and 0/64 with reversed channels. | Progress toward goals 5, 6 and 11. This trained checkpoint uses a shared motion estimate and specialized modules. The camera, caption vocabulary, push magnitude and sound source are tightly constrained. The board planner is separate. |
| [Choosing between evidence and search](results/spectrum/choice/report.md) reached 38 of 60 goals, compared with 28 for a fixed question and 38 for always targeting the question. It spent 42 extra resets versus 60 for both question controls. | Goals 6–9 and 11. The adaptive model predicted 30 of its 38 hits and had more wrong forecasts than always asking a targeted question. It needs to recover from multiple errors in a borrowed rule. |
| [Guided planning](results/spectrum/guided.md) reached 29/32 on the previous goals and 30/32 on new ones, preserving the wider planner’s successes. The wider control reached 13/32 within the time allowance and 14/32 without it. | Progress toward goals 2, 8 and 11. The guided planner used 43% less CPU time than widening in the first fresh run. It simulates 64 paths per word. The [roadmap](ROADMAP.md#the-next-build-in-order) retains these measured results as controls. |
| [Integrated local model](binary/SPECTRUM.md) exchanged a 113-byte rule, rejected the prior rule on the target and preserved both earlier tasks across reload. In [one worked example](results/spectrum/demo.json) it reached the 8-, 16- and 24-step goals. | Progress toward goals 2, 4–9 and 11 under a supplied relationship family. A retry solved that example at 32 steps. On [32 unfamiliar worlds](results/spectrum/planning.md), widening improved exact goals from 5 to 12 at 3.8 times the CPU cost. This wider planner is the control for the guided search above. |
| [093](results/093-memory-pressure/report.md) recalled the right compact rule on all 72 returns across three unfamiliar materials. | Can memory continue growing without damaging old skills or exceeding a practical RAM budget? |
| [113](results/113-buckets/report.md) reduced target observations from 16 boards to four per command and kept all 312 paths exact. [119](results/119-counter/report.md) distinguished 23 explanations in each of 48 ambiguous cases using one or two grains. | Can the model discover its own tests when the available interventions and physical rules change? |
| [122](results/122-retain/report.md) kept all 404 original successes on fresh goals and added three with a separately fitted planner. A simpler retry also added three at the same cost. | Can the model learn when to use each skill and reliably outperform equally costly alternatives? A general advantage from combining skills is still unproven. |
| [123](results/123-outcomes/report.md) kept all 395 fresh log successes and added four for 34.3% more board updates. The 122 retry added eight at equal cost. All 407 historical successes of 122 reproduced with its retry selected. | Can a planner use the first search to choose a better retry? Goals 4, 5 and 8 still need evidence that skills can be combined reliably within a fixed budget. |
| [124](results/124-guard/report.md) used up to 93 packed trace bytes and retained all 384 initial successes. It added five for 35% more updates. The 122 retry added eight. Previous choices were unchanged. | Can a trace identify when a failed forecast needs another observation instead of more search? The extra step displaced more correct prefixes than it rescued. |
| The [124 alignment diagnostic](results/124-guard/alignment.md) established a minimum of two extra boards and 1,441 grains for one unresolved target. It recovered all links and four goals after scoring. | The next study tested the proof on fresh layouts with and without its assumptions. |
| [125](results/125-witness/report.md) certified all 24 targeted maps at the minimum two extra boards each. Log reached 24/24 goals and shuffling reached 1/24. No extra questions on 12 solved layouts. | Goals 6 and 7 advanced under explicit assumptions. There was no certificate on 24 harder layouts, and one reachable goal was missed despite an exact map. |
| [126](results/126-inquiry/report.md) trained three networks in a 1,365-second RTX 4090 run. The large spatial model beat the transformer on motion in both streams, but lost to the smaller spatial model on regional worlds and missed two of ten comparisons. | Goal 1 has evidence for this task with one initialization. Goals 2 and 3 remain open. [128](binary/HYBRID128.md) tests whether mathematically designed questions and consistent completions help the frozen models. |
| [127](results/127-anchor/report.md) created a missing witness. Two boards sufficed on 31/32 primary layouts. All 96 maps and 192 paths were exact with the fallback. The 122 retry reached 95 goals. In the 125 replay all 12 blind layouts were recovered and all 48 other decisions preserved. | The proof for goals 6 and 7 requires a common pair of horizontal shifts per command. The 12 mixed cases remain open. A wider search solved every 127 goal after scoring at 75.2% more updates than log. Test goal 8 at matched cost on fresh layouts. |
| [128](results/128-hybrid/report.md) combined a frozen 126 model and 127 board design. It passed 6/6 primary comparisons. With a shared decoder, learned uncertainty gave 3,198 exact regional paths versus 1,525 for count design, at almost identical certified coverage. | Goals 5–7 gained evidence on a supplied family of regions. With the same board, the difference between small and large was inconclusive on regional motion. [129](binary/RANK129.md) tests learned choice under harder, unseen region geometry. |
| [129](results/129-rank/report.md) trained a decoder and question ranker on the 4090. The ranker beat count and random on both streams. Against variance its reduction was 0.95% on familiar worlds and −0.35% on transfer. Five of six primary comparisons passed. | The overall test missed. The 32 choices all return 144 new directions. [131](binary/BRIDGE131.md) studies whether more placements help the same frozen decoder under this budget. |
| [130](results/130-forest/report.md) fitted 5,724 bytes of integer direction tables. With the same model and 144 new readings, optimizing over all readable placements cut 16-step cell errors by 16.0% and 19.1% versus single parity. CPU median was 8.25 ms for one world excluding simulation and scoring. | Goals 2, 3 and 6 advanced. Learning and inference were integer, while generation and reporting used floats. The table size excludes the program and work arrays. No matched transformer timing. Only two transfer paths were perfect. |
| [131](results/131-bridge/report.md) passed 8/8. Combining 129's frozen decoder and 130's optimizer cut errors by 38.0% and 24.3% over the ranker. On transfer, switching to neural placement helped the neural decoder but hurt the integer table. | Evidence for goals 5 and 6 with one neural fit. The integer table missed fewer directions on transfer yet made more forecast errors. [132](binary/CROSS132.md) tests whether five starts of the same architecture prefer their own observations and whether they cooperate. |
| [132](results/132-cross/report.md) replicated all 20 comparisons with parity and the table across five starts on one shared corpus. Having each decoder choose its own board saved 0.013% on familiar worlds and 0.13% on transfer. Only transfer passed the matching test. | Neural questions shared about 138 of 144 readings. Pooling the completion probabilities helped on both streams. Can we tell which wrong directions matter most to a forecast? |
| [133](results/133-influence/report.md) weighted uncertainty by predicted influence. Using 32 imagined futures on CPU cut 16-step error by 1.87% and 1.71% even though the table missed more directions. A single forced mistake at high influence cost over twice as much as one at low influence. | Goals 2 and 6 advanced with supplied mathematics. The method produced 100 fewer perfect paths on globally paired worlds. Can observed evidence tell us when to keep the simpler choice? |
| [134](results/134-adaptive/report.md) used observed agreement to switch between uncertainty and influence. It kept all 1,501 perfect familiar paths from the uncertainty baseline and lowered errors by 2.37% on familiar and 1.74% on transfer worlds. | The rule skipped simulations on 25.3% of familiar worlds. Unanimity missed 81.0% of single exceptions before the extra question. Can the model retain global evidence while allowing a local exception? |
| [135](results/135-exceptions/report.md) kept a general rule with sparse exceptions, lowering errors by 40.23% on single exceptions and 15.06% on scattered ones. A compact patch of the same 36 exceptions increased errors by 2.90% versus 134, missing the 1% cap. | Evidence for goals 6 and 7 is conditional on supplied geometry. A secondary fallback reused 134 on clustered evidence. Will it preserve accuracy on irregular patches, stripes and multiple small regions? |
| [136](results/136-selector/report.md) trained a small integer selector on 8,192 worlds. It did not beat the stronger fixed decoder on either primary stream. A separate learned allocation of 24 fifth observations per 32 worlds outperformed a matched random allocation on five streams by more than two paired standard errors. | Goals 5, 6 and 8 remain open. Is the value of another observation predictable beyond simple uncertainty and disagreement? On new shapes even a perfect switch could save only 0.524 errors per world over 134. |
| [137](results/137-allocation/report.md) allocated the same number of observations on 28,672 fresh CPU worlds. The 136 ranking saved 3.19% versus disagreement in mixed groups and 0.11% within families. Only 8 of 14 checks passed. | Goals 6 and 8 gained evidence in mixed groups. At all three budgets the learner had fewer perfect paths than disagreement. Can the value of learning about a second direction improve the ranking? |
| [138](results/138-value/report.md) estimated the benefit of learning two directions from one reading. The resulting integer ranking lowered errors against 136 by 0.496% within families and 0.253% in mixed groups at equal observation budgets. Six of ten checks passed. | Goals 2, 6 and 8 gained evidence. The 3,270-byte tree model missed the 1% target twice. The joint score alone had lower error in five of six single-family streams. Can public evidence guide the choice without costing perfect paths? |
| [123's integer stopping rule](results/123-outcomes/math.md) agreed with exact rational arithmetic on all 1,344 training decisions. The weights and three distinct threshold tables would take 160 bytes packed. | Projections and loss calculations still use floating point. Test the full search with integer probabilities, check for overflows and measure total memory. |
| The [CPU studies](binary/ROUTES.md) reused a 74-byte prediction graph. The [122 ranking module](results/122-retain/math.md) uses floating-point coefficients and calculations. | The graph size excludes routing, memory and search. The later CPU test covers ranking inside the shared planner. An end-to-end integer implementation remains open. |

## A demonstration to aim for

Two ordinary computers start with different experiences. One discovers a rule in an unfamiliar world and sends a compact description to the other. The second tests it, resolves a conflict with an older rule and uses both to solve a problem neither model could solve alone. Both can still perform their earlier tasks. Someone else can replay the discovery and check the arithmetic, time and memory costs.

## How to revisit these goals

When an experiment changes the evidence, link its report here and say which goal moved, what it cost, which earlier abilities were checked and what is still uncertain. Track the active milestone in the [roadmap](ROADMAP.md) and keep technical details in the [research handoff](binary/ROUTES.md). The [scaling proposal](binary/PLANNING-SCALE.md) covers when a larger training run would be informative.
