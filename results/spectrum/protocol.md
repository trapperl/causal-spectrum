# Can extra CPU time solve more 32-step goals?

## Frozen comparison

The [development case](demo.json) informed the design, including inspection of the known route after the decision, sample count, search widths and CPU allowance. Exclude it from scoring. Freeze this file, [evaluation](../../binary/spectrum_check.py), [original planner](../../binary/spectrum_plan.py) and [retry](../../binary/spectrum_refine.py) together on the branch before the first run.

* Use 32 independent seeds 32640100 through 32640131 inclusive. For each seed use the [demo generator](../../binary/spectrum_demo.py), layout 3 and challenge 20. Start with 144 occupied cells on a 24×24 board. Generate a reachable target with 32 hidden binary actions. No filtering, replacements or intermediate targets.
* Learn each map directly from eight reset boards. All planners get the same resolved map, start, target and horizon. They get no world seed, generating actions or simulator calls. Execute the selected plan in the independent simulator after choosing it. This isolates planning with fully measured directions. Transfer under uncertainty is a separate question.
* First try the original width-16 beam. If it succeeds, stop. Otherwise compare two ways to spend more time. One reruns the same planner at width 48. The other scores every eight-action beginning and ending with 32 shared random samples (seed 32178), ranks pairs by summed integer log loss, then tries every 16-action middle for the top pair only. Keep the first plan unless predicted endpoint error strictly decreases. Never combine the two retries.
* Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. Use one CPU process, no GPU. Charge both retries for the same initial search. Alternate their order by seed parity. Allow 2.5 seconds of process CPU time per world and method, excluding common graph compilation, observation, target generation and scoring. Run to completion for reproducible records. A late retry falls back to the first plan. A late first answer counts as a failure with a missing endpoint. This scoring deadline allows different work and actual CPU use. It does not interrupt execution.

## Decision

The primary measure is the number of exact executed endpoints within the allowance. Compare the new retry with widening on paired worlds. Report both directions of disagreement. Call an advantage only for more successes and a two-sided exact paired binomial test below 0.05 on discordant worlds. A tie or inconclusive result leaves the choice open. Report the initial beam separately. Keep the 8-, 16- and 24-step development successes as regressions.

Report final cell errors across available answers, whole-path forecast errors, late or missing answers, actual CPU time, peak memory of the combined run and graph transitions. These transitions exclude the original planner's approximate projections. The methods have different costs per transition. Repeat once to audit all deterministic records. Use the first run for timings. This comparison alone cannot establish matched operation counts, consumer hardware performance or an advantage over transformers.
