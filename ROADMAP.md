# Causal Spectrum roadmap

**Build one local model that learns from experience, decides what to ask, plans toward a goal and can pass a useful discovery to another model.** It should improve while running and keep its old abilities. The [eleven goals](GOALS.md) define the ambition. This page sets the order of work.

[Run the first integrated model](binary/SPECTRUM.md) · [See the saved demonstration](results/spectrum/demo.json) · [Review prior evidence](binary/ROUTES.md)

## What kind of model are we building?

A **causal world model with memory and a planner**. Give it an observation, the actions it can take and a goal. It should learn what changes when it intervenes, simulate alternatives, choose a plan and check what actually happened. When two explanations disagree, it should be able to ask for the observation that would change its decision.

Imagine a machine with unfamiliar buttons and lights. Ask the model to turn on two lights and leave a third off. It should test buttons, work out which effects depend on order, predict the sequence and try it. On another machine it should test which rules still apply. When it returns to the first machine it should remember how that one worked.

We want the same learning and planning machinery to serve different environments, with replaceable skills and compact, inspectable memory. A language interface could translate a request into a goal. The core test is what the model can learn, predict and accomplish. The current implementation handles one family of binary boards. The button example is a future test.

## What we should be able to show someone

Give two ordinary computers different experiences. One sends a compact rule. The other finds a conflict with its memory, chooses a test and uses the answer to reach a goal it previously missed. Restart both. They still handle their old tasks. Withdraw the rule and the recipient can explain which conclusions now lack evidence. A third person can replay the decisions, cost and outcome.

**Where we are.** Two local processes exchanged a 113-byte rule and retained earlier tasks. The [guided planner](results/spectrum/guided.md) solved 29 of 32 previous goals and 30 of 32 new ones with measured maps. In the [60-world test under uncertainty](results/spectrum/choice/report.md), deciding when to ask reached 38 goals with 42 extra readings. Always asking a targeted question reached 38 with 60 readings and better forecasts. The fixed question reached 28. Fully measuring these maps reached 53.

**Next decision.** When should the model abandon a borrowed rule and pay for enough direct evidence to replace it? Both one targeted reading and more search failed on 20 of the 60 worlds. With six hidden errors, the adaptive system reached just one of 12 goals.

## Build order

| Milestone | What someone can do | Evidence needed to move on |
|---|---|---|
| **1 · A working local model** · Prototype available | Learn a layout, save it, reload it, ask a question, exchange a rule, plan and replay. | The [single-command demo](binary/SPECTRUM.md#run-it) and the two-process exchange agree. Conflicting observations leave memory intact. A withdrawn claim leaves no invented measurements. |
| **2 · Reliable planning** · Recovery in progress | Give a start, target, horizon and compute budget. Get actions and a forecast. Inspect where a miss came from. | The [frozen test](results/spectrum/guided-protocol.md) showed a gain under shared CPU and update limits. Packed updates simulate more individual paths. The [first uncertainty test](results/spectrum/choice/report.md) exposed errors in transferred rules. Show that the model can detect and recover from several exceptions at a practical cost. |
| **3 · A fair CPU comparison** | Run Causal Spectrum and a strong transformer on exactly the same tasks. | Publish a reproducible win, tie or loss under the [comparison contract](#comparison-contract). Include the whole running system, training cost and an integer arithmetic audit. |
| **4 · Knowledge that survives change** | Learn a new rule during operation, use it on another layout, recover from a bad import and return to earlier work after restart. | Test the two-computer demonstration on fresh layouts, including changed laws and no valid sender. Show a combined success neither model achieved alone at equal total cost. Report false transfers, abstentions, memory growth and old-task regressions. |
| **5 · A second useful environment** | Feed in a different stream of states, actions and outcomes through the same interface. Set a goal without editing the planner. | Start with the [button-and-lamp system](binary/WORLD.md) as a second adapter. Then use a recorded workflow with a replayable outcome, selected with the user. Keep both earlier tasks passing. Measure decisions improved on unseen sessions. |
| **6 · Independent discovery** | See the model propose a simpler rule or computation, look for a counterexample and share it if it survives. | Compare the candidate with a trusted calculation. Save assumptions, failures, exact work saved and a recipient's independent replay. Distinguish learned discoveries from algorithms supplied in code. |

These are proposed engineering milestones. A failed comparison tells us what to build next. It does not justify changing the score after seeing the outcome.

## The next build, in order

1. **Keep the existing controls.** Preserve the two sets of 32 measured goals, both earlier memories and the [60 decisions under uncertainty](results/spectrum/choice/summary.json). They are development cases now. Compare the [new policy](binary/SPECTRUM.md#choose-between-a-reading-and-more-search) with always asking a targeted question, a simple rule that asks only if no map is available, and full direct measurement.
2. **Know when to stop trusting a rule.** Use contradictions and measured path dependencies to decide whether a single correction still makes sense. If several errors remain plausible, ask about them or switch to direct coverage. Keep the old packet separate from new evidence.
3. **Spend observations where they matter.** Give the system a shared budget across worlds. Let it save readings on well-supported routes and spend several on a damaged map. Compare against a fixed distribution of the same total observations. Measure whether predicting the benefit of another question works better than measuring sensitivity alone.
4. **Score a plan the model can recognize as successful.** Freeze settings and new worlds before scoring. Count goals predicted and reached, all executed goals, false confidence, wrong paths, abstentions, readings, CPU time and memory. Include the ability to recover after restart. Carry this interface into the transformer comparison.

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
