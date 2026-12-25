# Causal Spectrum roadmap

**Build one local model that learns from experience, decides what to ask, plans toward a goal and can pass a useful discovery to another model.** It should improve while running and keep its old abilities. The [eleven goals](GOALS.md) define the ambition. This page sets the order of work.

[Run the first integrated model](binary/SPECTRUM.md) · [See the saved demonstration](results/spectrum/demo.json) · [Review prior evidence](binary/ROUTES.md)

## What we should be able to show someone

Give two ordinary computers different experiences. One sends a compact rule. The other finds a conflict with its memory, chooses a test and uses the answer to reach a goal it previously missed. Restart both. They still handle their old tasks. Withdraw the rule and the recipient can explain which conclusions now lack evidence. A third person can replay the decisions, cost and outcome.

**Where we are.** Two local processes can now do parts of this in the existing 24×24 world. A 113-byte packet helped the recipient reach the 8-, 16- and 24-step goals in one worked example. Both earlier tasks replayed correctly. At 32 steps the model forecast every chosen move correctly and still ended 108 cells from the goal. A correct world model can make a poor plan.

**Next decision.** Can this system solve unfamiliar 32-step goals reliably on a CPU? Start with the complete measured map to isolate search, then repeat from observations. Hold the earlier successes fixed as regression cases. Do not spend the next cycle tuning who receives a fifth observation.

## Build order

| Milestone | What someone can do | Evidence needed to move on |
|---|---|---|
| **1 · A working local model** · Prototype available | Learn a layout, save it, reload it, ask a question, exchange a rule, plan and replay. | The [single-command demo](binary/SPECTRUM.md#run-it) and the two-process exchange agree. Conflicting observations leave memory intact. A withdrawn claim leaves no invented measurements. |
| **2 · Reliable planning** · Next | Give a start, target, horizon and compute budget. Get actions and a forecast. Inspect where a miss came from. | Solve the recorded 32-step miss without seeing its generating actions. On fresh worlds improve exact 32-step goals at matched work against the frozen planner. Preserve previously solved cases and report the cost of retries. |
| **3 · A fair CPU comparison** | Run Causal Spectrum and a strong transformer on exactly the same tasks. | Publish a reproducible win, tie or loss under the [comparison contract](#comparison-contract). Include the whole running system, training cost and an integer arithmetic audit. |
| **4 · Knowledge that survives change** | Learn a new rule during operation, use it on another layout, recover from a bad import and return to earlier work after restart. | Test the two-computer demonstration on fresh layouts, including changed laws and no valid sender. Show a combined success neither model achieved alone at equal total cost. Report false transfers, abstentions, memory growth and old-task regressions. |
| **5 · A second useful environment** | Feed in a different stream of states, actions and outcomes through the same interface. Set a goal without editing the planner. | Start with the [button-and-lamp system](binary/WORLD.md) as a second adapter. Then use a recorded workflow with a replayable outcome, selected with the user. Keep both earlier tasks passing. Measure decisions improved on unseen sessions. |
| **6 · Independent discovery** | See the model propose a simpler rule or computation, look for a counterexample and share it if it survives. | Compare the candidate with a trusted calculation. Save assumptions, failures, exact work saved and a recipient's independent replay. Distinguish learned discoveries from algorithms supplied in code. |

These are proposed engineering milestones. A failed comparison tells us what to build next. It does not justify changing the score after seeing the outcome.

## The next build, in order

1. **Keep the failure reproducible.** Use the [saved example](results/spectrum/demo.json) for development. The planner gets the start and final target only. Earlier targets, simulator replies during search and the original command sequence stay unavailable.
2. **Identify the first lost option.** In an offline diagnostic, track whether the search generated a useful prefix, discarded it, merged equivalent states or ran out of budget. Record exact graph moves, projected updates, time and peak memory. The diagnostic may inspect the witness after the decision. Multiple words can reach the same state.
3. **Make extra thinking useful.** Return a verified incumbent plan at the first budget. Let a larger budget revisit discarded alternatives without losing that plan. A reachable goal with an imperfect result is a search miss. A wrong rollout is a prediction error. An unresolved rule is a reason to request evidence.
4. **Test the improvement on new tasks.** Freeze the planner, controls, resource limits and evaluation seeds before scoring. Use the same search interface for the transformer comparison. A fix unique to the worked example earns no general performance claim.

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
