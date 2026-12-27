# Causal Spectrum

**Which differences can a predictive model safely ignore?** Two observations can look different and behave identically. Others look identical until an action reveals what changed. This project studies how training pairs, eigenvectors and predictive memory affect that distinction.

**Research status.** The goal is [one multimodal predictive world model](GOALS.md) using bits and integers from training through planning, without gradients or backpropagation. The pictures, Stockfish score and Hangar champion came from separate systems. They do **not** demonstrate that this goal has been reached.

**[Full attribution table with evidence](RESULTS-AUDIT.md)** · **[Proposed architecture for review](desk/world-model.md)** · **[Where the mathematics changed results](results/spectrum/repairs.md)**

**[Integer chess repair](binary/CHESS-REPAIR.md)** · [Stockfish 19 results](results/154-chess-repair/report.md) · The new player scored 49.6% across five rated settings, versus 12.0% with separate addresses and 58.7% for the original replayed alongside. The selected player shared evidence by piece kind and left-right reflection. It kept zero further positional merges. [Verify all 2,944 games](binary/verify_chess_repair.js).

**[Double pendulum repair with direct action measurements](results/spectrum/direct-links/report.md)** · The integer controller held all 256 simulated starts during a 400 ms camera outage with stereo. At 600 ms it held 153, down from 164. The earlier interactive demo uses a different controller.

**[Integer drawing repair with the 79 learned pieces](binary/INK-REPAIR.md)** · [Training results](results/153-drawing-repair/report.md) · Masked ink F1 reached 60.9% on ten familiar animal categories. Recognition of drawings generated from blank pages is unmeasured. The original picture scores remain attributed to the original learner.

### Which mathematics produced which result?

**FAKE** marks a false attribution to the intended integer world model. It does **not** mean a measured score was fabricated. **REAL** identifies the specific mathematical operation or capability supported by the evidence. **ZERO** means the operation ran but made no full-detail merges.

| Result | What learned or acted | What the result establishes |
|---|---|---|
| **FAKE** · [Double pendulum blackout](results/spectrum/av/report.md) | FP camera, sound and motion fitting, with a derivative-based planner. Simulated sensors and supplied frequencies. | Sound affected control. The test did not use the integer world model. |
| **FAKE** · [Single pendulum](binary/BODY.md) | Integer tables and costs in Python, calibrated marker and timed sound cue | Sound accelerated recovery in simulation. |
| **FAKE** · [Four-switch JEPA](jepa/README.md) | Floating-point neural backpropagation | A separate comparison of response grouping. |
| **FAKE** · [Letters, sketches and photos](binary/PICTURES.md) | Style and local pattern counts, with floating-point calculations | These systems measured recognition and generation with supplied features. They did not learn the project's interchangeable parts. |
| **REAL storage · FAKE as part learning** · [146](results/146-pictures/report.md) through [152](binary/REACH.md) | 146 compressed a frozen count archive by equal updates. The drawing studies used counts, page summaries or local repair. | Storage savings in 146. No test of a shared representation learned through the project's mathematics. |
| **REAL · limited sharing** · [154 chess repair](binary/CHESS-REPAIR.md) | Exact conditional movement rows and successor refinement determine which self-play results can share a value. Supplied rules, integer outcome counts and search. | 310 wins, 15 draws and 315 losses in 640 rated games. No advantage established for sharing beyond piece kinds and mirror pairs. |
| **FAKE** · [Chess against Stockfish](results/play-and-tell/report.md) | Integer self-play tuned weights on 30 supplied features with a supplied search. A second learner described decisions afterwards. | The reported near-1570 setting measures this chess engine under its match conditions. It gives no rating for the proposed world model. |
| **FAKE** · [Chess Lab](binary/BOARD.md) | Floating-point gradient updates | An earlier, separate demonstration. |
| **REAL · prediction** · [Spectrum Chess](binary/ECHO.md) and [Chess in the Dark](binary/RAIL.md) | Integer outcome classes predict board changes. Move selection has its own logic. | Evidence about prediction in these settings. A playing score alone cannot tell us whether grouping improved moves. |
| **FAKE** · [Hangar champion](results/hangar-selfplay/report.md) | Route search used floating-point random choices and integer win counts. The champion replayed fixed buttons without sight or sound. | 490 exits in 500 tests measure a route on one level. |
| **FAKE** · [Doom 139–143](results/143-hangar/report.md) and [144](results/144-hangar/report.md) as general navigation | Route memory and corrections with supplied sensory features | The two 143 exits replayed recorded buttons. A fixed edit beat 144. |
| **FAKE** · [Chess and Doom commentary](binary/PLAY-AND-TELL.md) as reasoning that controlled play | An integer learner verbalized supplied facts after the choice | Tests sentence production. |
| **REAL test · ZERO merges** · [145](results/145-hangar/report.md) | The action-conditioned equality test ran. It combined zero full-detail histories in Doom or the cart. | The predictors used history. The full-detail results cannot be credited to merging. |

[How variables were discovered](research/bqp-cancellation-geometry/sudoku/representations.md) · [When a substitution is safe](docs/context.md) · [How a later action exposed hidden state](binary/DISCOVERY.md) · [Independent readings by Astra](desk/math-astra.md) and [Claude](desk/math-claude.md)

## Binary Causal Spectrum

**[Start with the roadmap](ROADMAP.md)** · [Run the local model](binary/SPECTRUM.md) · [Eleven project goals](GOALS.md) · [Research handoff](binary/ROUTES.md)

**[Watch Chess in the dark](binary/RAIL.md)** · Run `python binary/rail_build.py Chess-in-the-Dark.html`. The integer model followed human games from simulated images and sound, [recovering 231 of 256 missing eight-turn sequences](results/spectrum/rail/report.md) before the camera returned. Try the same moves with the microphones muted.

**[Play Spectrum Chess](binary/ECHO.md)** · Run `python binary/echo_build.py Spectrum-Chess.html` and open it. See the integer model forecast a castle, predict a human delay or play from the position yourself. After self-play it scored [364 versus 337.5 on the original match suite and 351 versus 321.5 on fresh openings](results/spectrum/echo/report.md) against the same opponents as [Chess Lab](binary/BOARD.md).

**[Would you trust this knock?](binary/LISTEN.md)** · Run `python binary/listen_build.py Listening-Lab.html`. Listen to a real shove, a decoy speaker and an exact copy. With the camera off, the controller [held 183/192 shoves and 191/192 speaker decoys](results/spectrum/listen/report.md). An identical recording still fooled it.

**[What changed in the double pendulum?](binary/IDENTIFY.md)** · Run `python binary/identify_build.py Diagnostic-Lab.html` and open the file. Watch a friction change fool the original controller. The new one recovered all seven lost holds and [handled 192/192 new changes](results/spectrum/identify/report.md) to the motor, friction or weight at the tip.

**[Reverse gravity without warning](binary/GRAVITY.md)** · Run `python binary/gravity_build.py Gravity-Lab.html` and open the file. Compare a controller that updates its estimate to one that keeps the original setting. The adaptive controller noticed the reversal in a median 140 ms and [handled 128/128 returns and shoves](results/spectrum/gravity/report.md).

**[Balance with the camera off](binary/AV.md)** · Run `python binary/av_build.py Blackout-Lab.html`. Inspect the shove, mute the microphones and replay it. With 0.4 seconds of missing images the double pendulum held in [256/256 trials with stereo and 0/256 muted](results/spectrum/av/report.md). The knock comes from simulated directional strikers.

**[Control a double pendulum and four lights](binary/BRIDGE.md)** · Run `python binary/bridge_build.py Two-Worlds.html` and open the file. Choose **Compare transfer** to watch the shared controller and local practice on the same held-out sessions. [What transferred and what failed](results/spectrum/bridge/report.md).

**[Try the trained pendulum](binary/BODY.md)** · Watch it swing up, shove it while its camera goes dark and compare hearing on and off. See its predicted images and its caption generated one byte at a time. The [capability plan](ROADMAP.md#capabilities-to-train) covers language, vision, sound, chess and video games.

**[CPU comparison](results/spectrum/duel/report.md)** · On 32 new goals, Causal Spectrum solved 30 and the same planner with a trained transformer solved 32. Causal Spectrum used 35.3% less CPU time than the primary transformer run. Only two worlds separated them. Run `python binary/duel.py fresh --html CPU-Comparison.html` to see how their choices differ.

**[Two models, one goal](binary/SPECTRUM.md#share-two-learned-rules)** · Run `python binary/spectrum_share_demo.py Shared-Rules.html` and open the file. Remove B’s 113-byte rule, replay the forecast and switch to batch 78535002, goal 11. The pair solved it with the same 84 credits spent by either improved solo. [See both wins and the limits](results/spectrum/share/report.md).

**[Milestone 4 · Repair a borrowed rule](binary/SPECTRUM.md#repair-a-borrowed-rule)** · Run `python binary/spectrum_repair_view.py results/spectrum/repair/example.json Rule-Repair.html` and open the file. Watch three checks uncover six errors and compare both forecasts with the actual board. On [60 fresh worlds](results/spectrum/repair/report.md) sharing the same 43 extra readings raised successes from 42 to 45, with one regression.

**[Milestone 4 · Can White spot the switch?](binary/OPPONENTS.md)** · Run `python binary/opponent_view.py Opponent-Lab.html` and open the file. Choose B, C and A for 32 games each. White infers a change from Black's moves and recalls its original strategy. [See the comparison and noisy failures](results/spectrum/opponents/report.md).

**[Live chess practice](binary/PRACTICE-CHESS.md)** · Run `python binary/practice_view.py Rook-Practice.html` for two-sided self-play or fixed defenders with known names. Both labs use the king and rook endgame.

The integrated CPU prototype learns from reset observations, keeps separate memories, tests a rule from another model and plans toward a goal. Run `python binary/spectrum_demo.py` from the repository root. [Guided search](results/spectrum/guided.md) reached 29 of the previous 32 goals and 30 of 32 new ones on measured maps. The [original decision policy](results/spectrum/choice/report.md) chooses between asking and searching. Run `python binary/spectrum_choice_demo.py` to see the decision change when a rule is wrong.

The [experiment 003 handoff](binary/NIGHT.md) explains how the model learns when to trust memory, gather more evidence or search for a new rule. It lists the GitHub mailbox paths and how to read the overnight results.

The [bias experiment](binary/BIAS.md) asks when a model should question its own memory. It repaired 85 of 87 previously accepted wrong rules with 4,096 noisy histories per rule. Shared sensor faults still fooled it.

The [reuse experiment](binary/REUSE.md) asks when old discoveries help with new problems. On 300 fresh simulated tasks, learning when to reuse previous rules recovered 221 exact solutions, compared with 157 for always reusing them and 95 for always starting over. Rare exceptions still caused false beliefs.

The [hypothesis discovery experiment](binary/DISCOVERY.md) asks whether a model can build a new explanation when all three earlier ones fail. The learner constructed exact predictive rules in 477 of 479 structured simulations that required new behavior. The study also covers unstructured readings, randomly generated machines and an effect that stayed hidden until action 17.

The [active experiment](binary/PROBES.md) asks which intervention could tell a real change from a sensor failure. The model learned individual actions and composed two of them in 835 cases where no single action could help. When every available action preserved the ambiguity, the model left the competing explanations open.

The [change experiment](binary/CHANGE.md) asks whether a provisional guess was wrong or the world changed while the model waited. Training by predicting hidden sensor readings gave 17,016 correct diagnoses in 17,393 simulated cases. A second version used clean training histories and could abstain. Synchronized sensor failures exposed a limit that no amount of replay can remove.

The [deferral experiment](binary/DEFERRAL.md) learned when to wait, saved two competing memories and revisited them after a restart. Of 17,393 deferred cases, the model answered 8,976 in the first window and got 8,930 right. Previously silent sources later helped it resolve another 7,323. Relaying old evidence through different devices left those cases open.

The [shared-source experiment](binary/SOURCES.md) asks when a model should question a unanimous answer. The binary learner grouped 12 devices by the errors they shared. Checking split votes and weakly supported agreement reached 97.64% accuracy in 51,200 simulated trials. Checking every time got three more trials right and used 79,993 more readings.

The [independent evidence experiment](binary/EVIDENCE.md) asks when a memory that fits every observation still needs checking. The binary model requested a new kind of measurement in all 2,498 ambiguous trials and skipped it in the other 2,622. With 10% noise in extra readings, it finished with 5,093 correct memories. The report compares learning when to ask from examples with using the math of equivalent observations.

The [memory recovery experiment](binary/RECOVERY.md) introduced one false tap at an undisclosed time. With noisy cross-checks, the model restored its full memory in 5,110 of 5,120 test episodes by the 48th reading. Half recovered and stayed correct by reading 12. The study includes false alarms, a control without new evidence and a two-error case where the same clues cannot identify the right memory.

The [sensory memory experiment](binary/SENSES.md) learned to remember a tone, track taps and use a later light to decide which memory mattered. It predicted both outcomes on 10,240 held-out simulations, including a version using shuffled signed bytes. Swapping the memories between episodes reduced each prediction to about chance. Changing the task exposed a missing way to group readings, which we tested in ten new worlds.

The [logic experiment](binary/LOGIC.md) learned which inputs determine each output from single actions. It recovered all 160 sets of dependencies and correctly applied the rules over 16 actions on held-out states. The study includes a restart test, smaller training sets, noise and cases where the evidence leaves an answer unresolved.

This branch preserves the [binary motion pilot](binary/README.md), its [implementation](binary/bitmotion.py), [tests](binary/test_bits.py), [results](binary/results.json) and [floating-point comparisons](binary/baseline.json). From the repository root, run the tests with Python 3.12 and NumPy 2.3.5.

~~~sh
python -m unittest discover -s binary -v
~~~

The learner matches binary answers across clean pairs to discover how locations move. It recovered four moves and composed them into 16 transformations across five runs. The simulator and input thresholds use floating point. The learner uses bits and integer counts. Confidence under noise remains a limitation.

The two masks in this experiment record strong positive and negative changes. A separate idea for future work is to track evidence for and against a prediction independently, so a learner can distinguish an untested prediction from one with conflicting evidence.

## Can a model learn motion and revise a prediction?

The [motion study](jepa/MOTION.md) learned four operations from paired examples and combined them into 16 transformations. On 240 transformed returns, frozen JEPA features yielded 166 correct links using learned maps and 165 using programmed maps in the same coordinates. The pixel version made 181 correct links and one false link on 80 decoys. A separate test asks how quickly a prediction should change after a surprise.

## Can a new observation resolve an old question without an ID?

The [associative memory experiment](jepa/ASSOCIATION.md) ranked the intended memory first on 45 of 45 returning patterns. The JEPA matcher accepted 35 links, rejected all 180 decoys and left ten returns open. The report compares the same math on pixel changes, tests different group counts and investigates location shifts.

## Which open questions deserve a second look?

A [persistent observation memory](jepa/MEMORY.md) retained 225 unresolved cases across process restarts. With 45 new readings it recovered 32.39 of 45 missing counts on average over all 720 orders of six opportunities. The strongest rule waited for the clearest conditions and used the learned ranking, recovering 37 on average. The report compares timing, angular features, the length of stored history and the cost of a larger budget.

## When should the model change perspective?

In the [two-sensor experiment](jepa/ACTIVE.md), a learned controller chose when to repeat a measurement, switch sensors or pause. It recovered **315 of 360** discrete counts and withheld a count on all 180 continuous controls. The experiment traces all 45 unresolved cases to premature pauses or sensor choices. A later session with clearer readings recovered those 45 at additional cost.

## When should the model look again?

A [stopping rule learned from repeated observations](jepa/STOPPING.md) recovered all 180 evenly spaced counts using **1.50 views per event** on average, matching four fixed views. It recovered 117 of 120 uneven counts, made two errors and withheld one answer. It also withheld a count on all 60 continuous controls. The report separates deciding how many groups exist from assigning individual events.

## Counting noisy outcomes

The [group-count experiment](jepa/COUNTS.md) asks how many outcomes exist without supplying the answer. At per-pixel noise 0.25 the spectral estimator recovered 3, 4 and 8 groups in all 60 evenly spaced trials. At 0.50 it missed eight every time. In a follow-up, pooling four independent views recovered eight in 20/20 trials. Uneven and continuous responses reveal where the count becomes unreliable.

## Can the model discover the groups?

On clean images, an [unsupervised spectral graph](jepa/DISCOVERY.md) learned the same response groups as the hand-written brightness rule. Both reached **94.16%** on hard selector cases with validation-based stopping and **84.69%** at the fixed endpoint. A separate stress test found that slight noise merged the graph components. The report compares discovery from pixels and two neural layers.

## Distinguishing possible futures

On the selector task, adding a penalty for confusing two possible futures raised hard-case accuracy from **78.25% to 88.23%** with spectral pretraining and identical paired examples. A version that used response groups from ordinary observations reached **86.06%**. The [90-run comparison](jepa/SEPARATION.md) includes the baseline, exact grouping, spectral grouping and a separate validation study.

## Does teaching easy cases first help?

In a [conditional choice experiment](jepa/CURRICULUM.md), one lamp determines which of two others to copy. With the spectral encoder, easy-first training beat shuffling the same examples by 4.86 percentage points halfway through on cases where the candidates disagreed. The lead shrank to 0.26 points after 160 more identical updates. The report includes 60 runs and a check on fresh layouts.

## Three-action relay

Can the model compare two earlier flashes and predict the response on a third display? Training from scratch stayed near 50%. In an exploratory follow-up, we froze the four-switch encoders and trained a predictor that multiplies two learned signals. On withheld action combinations, the baseline reached **50.13%**, exact grouping **82.12%** and spectral grouping **84.85%** across five seeds. See the [relay experiment and reproduction instructions](jepa/RELAY.md).

## Four switches

A [1,009,088-parameter JEPA](jepa/README.md) predicts the response of a switch after its cue disappears. Spectral grouping improved early accuracy from 97.60% to 99.79%. All methods reached 100% at the final checkpoint. A separate exploratory test found a larger advantage when the cue was dimmed. See the [protocol](jepa/PROTOCOL.md) and [all 15 runs](jepa/results/four-switches.json).

## Start here

| Goal | Open |
|---|---|
| Train and evaluate the million-parameter model | [CPU instructions and results](jepa/README.md) |
| Run the four-pattern experiment | [Notebook with recorded outputs](jepa_context_experiment.ipynb) |
| Follow the proof from contexts to eigenvectors | [Contextual equivalence](docs/context.md) |
| Find an earlier proof, study, or experiment | [Index of 233 research documents](RESEARCH_INDEX.md) |
| Look up an R-number | [Quantum study register](docs/quantum-index.md) and [four proof notes](docs/quantum.md) |
| Compare DINOv2 with JEPA | [Visual features, PCA and alignment](docs/dinov2.md) |
| Plan a run on the RTX 4090 | [Compute environment and run requests](COMPUTE.md) |
| Check archive provenance | [Inventory and publication edits](ARCHIVE.md) |

## Reproduce the four-pattern experiment

Use Python 3.12 with NumPy and Jupyter. From the repository root run

~~~sh
python -m pip install -r requirements.txt
python -m jupyterlab jepa_context_experiment.ipynb
~~~

Run all cells in order. The notebook generates its own data. No downloads, GPU or credentials are needed after setup.

The spectral method recovered the intended grouping in all 24 constructed tables. A separate small neural encoder fit each table at each of five initializations. At 128 sampled entries per table, spectral recovery was 100% with both neighbors visible and 57.9% with one hidden. Each condition used the same draws. The model saw all four input patterns in training, and the block boundaries were known. These measurements describe a controlled example. Generalization to new tasks and benefits for larger models remain open.

## Mathematical archive

The [quantum-computation collection](research/bqp-cancellation-geometry/README.md) and [Sudoku and exact-one collection](research/bqp-cancellation-geometry/sudoku/README.md) preserve the earlier proof drafts, experiments, software and results with their original directory structure. The root requirements cover the two JEPA experiments. Individual archive documents describe their own environments.

Read the [joint proof audit](research/bqp-cancellation-geometry/joint_proof_audit.md) and [latest universal proof attempt](research/bqp-cancellation-geometry/sudoku/universal_attempt.md) alongside the individual results. Neither P versus NP nor P versus BQP is settled by this work.
