# 119 · What should the model question when everything looks right?

**The model found 23 explanations for each of 48 perfect calibration replays.** It chose a test by predicting which answers would distinguish those explanations. One or two grains identified the correct map in every case. Across all 72 fresh worlds, the model recovered every link and all 144 held-out 32-step paths.

**The model reached 46 of 72 goals requiring 24 commands.** Each search considered 16 complete sequences out of 16,777,216, as well as partial sequences and estimates of their future effects. A wider search that ranked prefixes by their current distance to the goal reached 9/72. On every miss the model correctly predicted where its chosen plan would finish.

The study passed all ten [frozen checks](https://github.com/trapperl/causal-spectrum/commit/7255868d4775c17018edfd69f4e7908b03488c2e). The [12-world pilot](pilot.json) missed the grain-saving threshold. Exploratory checks of search failures and timescales are separate.

[Protocol](protocol.md) · [Math](math.md) · [Full scores](summary.json) · [Independent replay](replay.json) · [Search traces](trace.json) · [Time horizons](timescales.json)

## From 838 wrong links to a general test

The [118 failure](../118-pair/report.md) showed that predicting every observation correctly could leave an entire direction unseen. Here the learner uses one command to identify three classes of sites. It then asks whether two known moves on the other command explain everything uniquely. The [algorithm](../../binary/scope_alternatives.py) allows the two layouts to pair moves differently, and even allows two classes to share a move.

An example is world **21900001**. The original target panels replayed perfectly after calibration, yet 780 links were wrong. The model first tried a grain at site 24 under command 0. It moved six columns left, a familiar answer that left **12 of 23 explanations** possible. A second grain at site 0 moved one column left and left only one explanation. This was the case where the source and target had exchanged the two horizontal moves. Blindly carrying over the source pairing treated the first answer as conclusive and certified all 780 errors.

The counterfactual part is concrete. Before measuring a grain the learner predicts the response of every remaining map to that same intervention. It stores the sets of explanations that each possible answer would preserve. A real observation selects one of those sets. This gives the learner a reason to seek evidence even without an error signal.

## What the observations bought

Every policy began with the same 1,800 calibration transitions, including 72 isolated probes, and 1,234,270 grains. The table shows costs beyond that point. An exact map has all 4,608 links correct. A certified map is one the policy regards as uniquely identified. The false certainty column tests that claim.

| Policy | Extra boards | Extra grains | Maps called certain | Exact maps / 72 | Wrong links | Wrong links called certain | Exact paths / 144 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Use source evidence to choose a test | 72 | 72 | 72 | 72 | 0 | 0 | 144 |
| Choose using target evidence alone | 79 | 79 | 72 | 72 | 0 | 0 | 144 |
| Place two grains together | 48 | 96 | 72 | 72 | 0 | 0 | 144 |
| Trust the source pairing | 48 | 48 | 72 | 60 | 9,318 | 9,318 | 120 |
| 118 on these worlds | 0 | 0 | 24 | 36 | 27,550 | 0 | 72 |

All five methods reproduced all original target panels. The 118 policy flagged the incomplete layouts as provisional. The trust control made a stronger claim and got every changed layout wrong.

- **Paired and shuffled.** One grain per layout resolved each of 24 maps. Target-only selection needed 35 grains. The mean saving was 0.458 grains per world (paired SE 0.104).
- **Changed.** Source-guided selection needed 24 grains across 12 layouts. Target-only selection used 20. Source information had a cost when the pairing changed, even with a safe update.
- **Merged.** In all 12 layouts the two classes really did share a movement. The previous answers were accurate. Two observations per world established why they were accurate.
- **Unselected double omissions and ordinary controls.** Calibration already resolved all 24 layouts. No policy spent another board.

Two simultaneous grains identified every stress layout in one transition. The choice between that policy and adaptive probing depends on whether grains or reset transitions are more expensive. The [mathematical note](math.md) explains the lower bound and the response counts.

## How far could the model plan?

The [planner](../../binary/scope_flow.py) sees a new start and a reachable final board. It receives neither the generating word nor any intermediate boards. It advances candidate prefixes with the frozen 110 predictor and inferred routes. For each prefix it estimates how mass could flow during the remaining unknown commands, including blockage and competition for destinations. It keeps eight candidates at each step. Each proposed solution is evaluated in the actual simulator after search.

| Method | Exact board steps per goal | Approximate updates | Complete sequences considered | Goals reached / 72 | Predicted chosen endpoint exactly / 72 | Mean wrong cells vs goal |
|---|---:|---:|---:|---:|---:|---:|
| **Flow, width 8** | **350** | **3,662** | **16** | **46** | **72** | **199.5** |
| Direct distance, width 8 | 350 | 0 | 16 | 1 | 72 | 580.0 |
| Direct distance, width 110 | 3,994 | 0 | 220 | 9 | 72 | 464.0 |
| Flow with 118 routes | 350 | 3,662 | 16 | 21 | 36 | 444.0 |

The comparison with wide search uses a 4,096 board-update cap. One approximate update mixes two possible actions on the whole board, while an exact update evaluates one action. This accounting does not imply equal runtime or a speedup. Computing approximate futures costs work. It replaces an exponentially growing tree with a bounded set of weighted forecasts.

Flow reached every goal met by each comparator and additional goals. Its paired gains were 62.50 percentage points over direct search (SE 5.75), 51.39 points over wide search (SE 5.93) and 34.72 points over flow using the prior maps (SE 5.65). Each world contributed one long goal. All 46 successes also recovered the original sequence. Other solutions may exist.

The short control used a separate start and all 256 eight-command sequences. The new maps gave 18,432/18,432 correct endpoints and reached 288/288 goals. The prior maps gave 9,252 correct endpoints and reached 220 goals.

### Where did the winning sequence disappear?

A separate [replay of the full search](../../binary/trace119.py) used direct graph evaluations, checked every saved ranking digest and then looked up the position of the original sequence. The winning prefix survived through step 24 on all 46 hits. On all 26 misses, search discarded it between steps 4 and 13. The median was **step 6**, and 20 of 26 had dropped by step 8. For example, in 21900000 the true prefix ranked first at depth four, fifth at five and thirteenth at six. Only eight candidates survived.

This localizes a problem for the next study. Early decisions rely on the longest and most approximate projections. A planner could allocate more alternatives to those early decisions, then narrow the search later. Any change should face the same total work limit on fresh worlds.

## How long does a choice remain visible?

This exploratory test uses new starts on the same 72 worlds. It asks a different question from forecasting a specified program. **If every subsequent command is unknown, does the final state still tell us which action started the process?**

The [diagnostic](../../binary/timescales119.py) forecasts both possible first actions before simulating the outcomes. It then draws 16 random continuations per world. For each it executes both first actions with the *same* continuation, giving 2,304 endpoints per horizon. The closer prediction gets credit, with ties worth half. The comparison uses the same forecasts at three spatial resolutions. Regional values are mean grain occupancy in aligned, non-overlapping squares. No material labels are used for averaging.

![First action identification at eight horizons using individual cells, 4 by 4 regions and 12 by 12 regions](timescales.svg)

| Steps | First action from cells | From 4 × 4 regions | From 12 × 12 regions |
|---:|---:|---:|---:|
| 1 | 100.0% | 100.0% | 100.0% |
| 2 | 100.0% | 100.0% | 84.6% |
| 4 | 100.0% | 82.0% | 71.1% |
| 8 | 96.2% | 74.0% | 67.8% |
| 16 | 86.4% | 69.7% | 65.0% |
| 24 | 80.5% | 65.3% | 60.9% |
| 32 | 75.0% | 63.4% | 58.0% |
| 64 | 66.8% | 56.4% | 53.6% |

At 64 steps, individual cells identified the first action on 1,538/2,304 trials. The advantage over 12 × 12 averages was 13.11 percentage points (paired SE 1.73 across worlds). A random choice averages 50%. The 16 continuations, the two interventions and the repeated horizons within each world are dependent.

The answer changes when the task is predicting **where the mass will be**. At 64 steps the model reduced mean squared density error relative to uniform placement over the free cells by 36.9% for individual cells, 76.8% for 4 × 4 regions and 89.8% for 12 × 12 regions. Each baseline is evaluated at its own scale. Using the true first action instead of averaging both forecasts reduced the coarsest density error by only 0.085%. Most of the predictable regional pattern was shared by the two choices.

The [distance identity](math.md) explains how this can happen. A forecast can describe the overall future very well while discarding the small differences that identify which action caused it. A useful timescale test should measure both. This study pooled one model's predictions at several horizons. It did not learn a hierarchy of time intervals or compare against a neural model.

## Scope and verification

The deterministic, resettable 48 by 48 simulator supplies measured boards. The model receives a displacement window, the shared partition assumption within a layout, and a maximum of three classes. Inference, observation selection and mean-field planning are supplied algorithms. The 74-byte predictor from [110](../110-probes/summary.json) excludes the interpreter, compiled tables, routing data and search. There was no neural training or backpropagation. The designed families deliberately make a displacement invisible. The results do not establish how common that situation is in other environments.

The CPU runner regenerated all 72 worlds, 21900000–21900071, and reproduced the decision. The first scored pass took 140.73 seconds wall time, 140.41 seconds CPU and 44,261,376 peak host bytes across all methods and evaluations. The [independent replay](../../binary/replay119.py) checked each target calibration, all 1,002 possible assignments in each inquiry, observed and counterfactual answers, and actual 24-command outcomes. The [search diagnostic](trace.json) and [time-horizon measurements](timescales.json) use the same inferred map hashes. The [handoff](../../binary/ROUTES.md) gives reproduction commands and the next proposed test.
