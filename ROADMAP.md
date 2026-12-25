# Causal Spectrum roadmap

**Build one local model that learns from experience, decides what to ask, plans toward a goal and can pass a useful discovery to another model.** It should improve while running and keep its old abilities. The [eleven goals](GOALS.md) define the ambition. This page sets the order of work.

[Run the first integrated model](binary/SPECTRUM.md) · [See the saved demonstration](results/spectrum/demo.json) · [Review prior evidence](binary/ROUTES.md)

## What kind of model are we building?

A **causal world model with memory and a planner**. Give it an observation, the actions it can take and a goal. It should learn what changes when it intervenes, simulate alternatives, choose a plan and check what actually happened. When two explanations disagree, it should be able to ask for the observation that would change its decision.

Imagine a machine with unfamiliar buttons and lights. Ask the model to turn on two lights and leave a third off. It should test buttons, work out which effects depend on order, predict the sequence and try it. On another machine it should test which rules still apply. When it returns to the first machine it should remember how that one worked.

We want the same learning and planning machinery to serve different environments, with replaceable skills and compact, inspectable memory. A language interface could translate a request into a goal. The core test is what the model can learn, predict and accomplish. The current implementation handles one family of binary boards. The button example is a future test.

## What we should be able to show someone

Give two ordinary computers different experiences. One sends a compact rule. The other finds a conflict with its memory, chooses a test and uses the answer to reach a goal it previously missed. Restart both. They still handle their old tasks. Withdraw the rule and the recipient can explain which conclusions now lack evidence. A third person can replay the decisions, cost and outcome.

**Where we are.** Two local processes exchanged a 113-byte rule and retained their earlier tasks. The [guided planner](results/spectrum/guided.md) solved 29 of the previous 32 goals, including all 12 earlier successes. On 32 new worlds the score was 30 for guided and 13 for widening under the same CPU allowance. Both forecasts were exact. Counting a late answer gives widening 14. The new planner used 43% less total CPU time than widening on the first fresh run.

**Next decision.** When the map is incomplete, should the model ask another question or spend that time searching? A more powerful planner can exploit a mistaken assumption just as efficiently as a correct one. Test the effects of a wrong rule on actual outcomes.

## Build order

| Milestone | What someone can do | Evidence needed to move on |
|---|---|---|
| **1 · A working local model** · Prototype available | Learn a layout, save it, reload it, ask a question, exchange a rule, plan and replay. | The [single-command demo](binary/SPECTRUM.md#run-it) and the two-process exchange agree. Conflicting observations leave memory intact. A withdrawn claim leaves no invented measurements. |
| **2 · Reliable planning** · Measured maps tested | Give a start, target, horizon and compute budget. Get actions and a forecast. Inspect where a miss came from. | The [frozen test](results/spectrum/guided-protocol.md) showed a gain under shared CPU and update limits. Packed updates simulate more individual paths. Keep those successes and test planning with incomplete evidence before moving on. |
| **3 · A fair CPU comparison** | Run Causal Spectrum and a strong transformer on exactly the same tasks. | Publish a reproducible win, tie or loss under the [comparison contract](#comparison-contract). Include the whole running system, training cost and an integer arithmetic audit. |
| **4 · Knowledge that survives change** | Learn a new rule during operation, use it on another layout, recover from a bad import and return to earlier work after restart. | Test the two-computer demonstration on fresh layouts, including changed laws and no valid sender. Show a combined success neither model achieved alone at equal total cost. Report false transfers, abstentions, memory growth and old-task regressions. |
| **5 · A second useful environment** | Feed in a different stream of states, actions and outcomes through the same interface. Set a goal without editing the planner. | Start with the [button-and-lamp system](binary/WORLD.md) as a second adapter. Then use a recorded workflow with a replayable outcome, selected with the user. Keep both earlier tasks passing. Measure decisions improved on unseen sessions. |
| **6 · Independent discovery** | See the model propose a simpler rule or computation, look for a counterexample and share it if it survives. | Compare the candidate with a trusted calculation. Save assumptions, failures, exact work saved and a recipient's independent replay. Distinguish learned discoveries from algorithms supplied in code. |

These are proposed engineering milestones. A failed comparison tells us what to build next. It does not justify changing the score after seeing the outcome.

## The next build, in order

1. **Keep the measured-map result.** Use [the guided planner](binary/SPECTRUM.md#give-the-model-more-time) for the next integration. Retain the [original demonstration](results/spectrum/demo.json), both sets of 32 decisions and the wider control. These are now development and regression cases.
2. **Find assumptions that could change a decision.** Trace which unmeasured directions influence a proposed route, including competing moves. Try different explanations consistent with the observations. Distinguish uncertainty about the rules from uncertainty about which path to try.
3. **Choose between asking and searching.** Compare one extra observation chosen for the plan with a fixed observation and with spending more time searching. Include valid imports, misleading imports and no valid sender. Execute the resulting actions in the hidden environment.
4. **Test on new layouts.** Freeze data, costs, controls and metrics before scoring. Report exact executed goals, wrong forecasts, false confidence, abstentions, observations, memory and CPU. Keep the fully measured planner as a reference. Use the same interface for the transformer comparison.

## Comparison contract

Specify numerical limits and the transformer configuration **before** scoring. The [earlier transformer comparison](results/126-inquiry/report.md) concerned a different task. It cannot answer this one.

| Keep fixed | Report side by side |
|---|---|
| Same unseen worlds, calibration replies, starts, reachable 32-step targets and hidden scoring simulator. Use a separate comparison if the models choose their own questions. | Exact goals, complete paths, wrong forecast cells and abstentions. Score actual executed plans as well as predicted success. |
| Same machine, thread limit, system RAM cap, time budgets and observation allowance. Run inference without a GPU. | Cold start, median and 95th-percentile latency, goals per second, peak process memory, model and retained memory bytes. Separate training time, data and hardware. |
| Same information and tuning access for both sides. Include a simple local baseline, the frozen integer planner and a competitive trained transformer. | Paired results by independent world and across training starts. State which method won at which cost. An advantage on a single task is local evidence. |
| Same recorded inputs for integer and high-precision references. | Audit update, prediction, scoring, search and table construction. Show overflow bounds and any changed decisions. Account for generation, reporting and historical training separately. |

The headline goals are to beat transformers on useful tasks, eliminate floating point from the model and compete using ordinary RAM. **All three remain open.** Milestones 1–3 address goals 1–3, 6, 8 and 11. Milestone 4 focuses on goals 4, 5, 7 and 9. Milestones 5–6 test generality and goal 10.

## How we choose work

Before starting a study, name the user-visible failure it could fix, the capability that would change and the baseline that must survive. Prefer changes that solve a previously missed goal, need fewer observations, preserve an old skill, reduce a real resource cost or expose an unsafe assumption. A small diagnostic is useful when it selects between concrete fixes to such a failure.

The [137](results/137-allocation/report.md) and [138](results/138-value/report.md) allocation results remain available as controls. The proposed next ranking comparison is parked. Resume it if a measured observation bottleneck prevents the integrated model from meeting a milestone.
