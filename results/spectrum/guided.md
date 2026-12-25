# Finding a 32-move plan by reasoning from both ends

**The new planner solved 29 of the 32 previous goals, including all 12 earlier successes. On 32 unseen worlds it solved 30.** The wider search reached 13 within the same CPU allowance and 14 when allowed to finish. No planner made a single cell prediction error on any chosen path. The remaining misses are failures to find the right actions.

[Use the planner](../../binary/SPECTRUM.md#give-the-model-more-time) · [Roadmap](../../ROADMAP.md) · [Protocol](guided-protocol.md) · [Commit before scoring](https://github.com/trapperl/causal-spectrum/commit/2d0241ab235ec1f32397bf224aba844803efae39)

## One recovery

On the first development world, the original search missed 110 cells and the wider search missed 98. Working backward left just two possible six-move endings out of 64. The guided search ruled out 277 prefixes by counting pieces in closed regions. Its best plan still had ten cells wrong. Moving two vertical commands from positions 24–25 to positions 9–10 fixed all ten. The independent simulator confirmed the result.

![Three final boards with 98, 10 and zero misplaced cells](guided-example.svg)

The [example program](../../binary/spectrum_example.py) checks that precise edit and regenerates the figure. The model had the starting board, goal, horizon and measured map. Only the evaluator saw the sequence used to make the goal.

## Results

| Goal set | Quick plan | Wider retry | Guided retry | Additional exact goals over widening |
|---|---:|---:|---:|---:|
| [Previous 32](guided-dev.json), used for development | 5 | 12 | **29** | 17 |
| [New 32](guided.json), scored after freezing | 6 | 13 | **30** | 17 |

Each column includes the quick plan. All scores use the predeclared 2.5 seconds of process CPU time per world. On the new worlds, both retries succeeded on 13, only guided succeeded on 17, only widening succeeded on zero, and both missed two. The paired two-sided exact binomial p-value is 0.0000153. The result supports the guided planner in this board family.

* **Effect of the time limit.** One fresh wider retry finished late. Counting its result changes 13 to 14, all of which guided also solved. On the previous worlds three wider retries finished late without changing the exact count. All guided answers were on time in both first runs.
* **Effect of editing a plan.** In the final implementation, guided search reached 23 of the previous goals before local edits and 29 afterward. On fresh worlds it went from 24 to 30. For fresh misses the remaining endpoint errors were 90 cells on seed 42852003 and 88 on seed 42852024. On the first of those, widening came closer with 66 errors. The three development misses were 32640106, 32640113 and 32640124.
* **Preservation.** The original 8-, 16- and 24-step successes take no retry. The guided planner also reached the [original 32-move goal](demo.json) that had missed by 108 cells with five observations and a shared rule. The earlier two-world memory and packet example still replays unchanged.

## What it cost

Fresh worlds, summed across 32 decisions. Latency figures are per decision in process CPU seconds. Endpoint errors count wrong cells after scoring any fallback.

| Method | Wrong endpoint cells | Total CPU seconds | Median | 95th percentile | Ordinary transitions | Fixed-point projections | Packed updates |
|---|---:|---:|---:|---:|---:|---:|---:|
| Quick | 2,182 | 11.70 | 0.292 | 0.733 | 29,632 | 386,598 | 0 |
| Wider | 1,338 | 39.80 | 1.242 | 2.379 | 97,804 | 1,240,056 | 0 |
| Guided | **178** | **22.80** | **0.598** | **1.722** | 69,750 | 388,282 | 646,181 |

The guided method used about **43% less CPU time than widening** on this run. After the common first plan, both retries had ceilings of 2,622 ordinary transitions and 32,864 full-board ranking updates. A packed update carries 64 individual simulations, compared with one approximate probability field per fixed-point projection. Counting the packed lanes individually, guided executed 41,425,334 logical transitions including ordinary moves and padded lanes. The speedup comes with much more parallel simulation. The ceilings do not imply equal instruction counts.

We used one Linux process on an AMD EPYC 9V74 CPU with Python 3.12.16, NumPy 2.3.5, single-thread numerical libraries and no GPU. The combined fresh run peaked at 47.7 MiB resident memory. Times include the initial search and all retry work. They exclude common graph compilation, observation and scoring. Each retry shares the initial decision, so adding the three totals would count that work repeatedly.

[First fresh timing](guided-cost.json) · [Development timing](guided-dev-cost.json) · [Replay timing](guided-audit-cost.json)

On replay the deterministic commands, outcomes and work counts matched. Timings varied. Five wider retries and one guided retry ran late, yielding 13 and 29 exact goals respectively under the deadline. The protocol uses first-run timings. The public iterator lets callers stop after the first answer. It has no timer that interrupts a running retry.

## How the planner decides where to search

Think of each of the 576 cells as a vertex with two outgoing arrows. A piece follows the chosen arrow unless the destination is occupied or two pieces compete for it. The planner exploits the geometry of that graph in two different directions.

### Proofs that a route cannot work

* **From the start.** If both arrows from every vertex in a region stay inside the region, its piece count cannot decrease. A route putting five pieces in such a region can never reach a goal with four there. [Directed reachability](../../binary/spectrum_cuts.py) finds these closed sets by following arrows from each cell and taking complements of the sets that can reach each cell.
* **From the target.** For a given move, two adjacent arrows pointing away from each other form a boundary. The row or column splits into independent chains. [Local inversion](../../binary/spectrum_endings.py) checks all inputs to each short chain and keeps the facts shared by every matching predecessor. If none match, that ending is impossible. Repeat for the last six moves. Chains longer than 14 cells and rings without a boundary contribute no constraint.

Both proofs assume the supplied map. A path that passes the tests might still fail. We check the rejection rules against exhaustive short examples, including motion across board edges.

### Estimates for the remaining choices

After an initial miss, try a beam of at most 48 partial plans. The width is the same as the previous retry. The difference is how we fill those places.

1. **Estimate likely endings.** Project occupancy until six moves remain, then forecast each surviving ending with its commands fixed. Prefer up to four endings with low log loss when drawing sample futures. Keep all allowed endings for the final enumeration.
2. **Try 64 balanced futures per prefix.** Index them by six bits. Each unknown action is the parity of a different nonempty subset of those bits. Every pair of unknown actions takes each of the four possible values exactly 16 times. The higher-order combinations are correlated. All competing prefixes at the same depth face the same trials. One 64-bit word holds the outcomes of one cell across the trials.
3. **Score cells and neighborhoods.** If a cell is correct in h trials, its smoothed match estimate is (2h + 1)/130. Sum the integer log losses across cells. Add a penalty for local excesses and deficits of pieces, using a weighted sum of each cell and its four neighbors once and twice. Carry forward five eighths of the parent's excess score above the best at its depth. This dampens changes from one batch of samples to the next.
4. **Keep the closest real sequence.** Every sampled sequence has an exact simulated endpoint under the model. Stop on a direct hit. Once at most 64 continuations per retained prefix survive the ending test, try all of them.
5. **Repair a miss.** Spend any remaining allowance on small changes to the best command sequence. Flip one or two commands, move and replace a short block or rewrite six neighboring commands. Keep only improvements. Replay a replacement through the original graph before returning it.

The likelihood and neighborhood scores are estimates. A low rank can still cost a solution. The comparison measures the combined planner and cannot assign a separate causal effect to each change.

## Reproduce

From the repository root with the Python and NumPy versions above, run the following.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_spectrum*.py'
python binary/spectrum_guided_check.py --development --audit results/spectrum/guided-dev.json
python binary/spectrum_guided_check.py --audit results/spectrum/guided.json
python binary/spectrum_example.py | cmp - results/spectrum/guided-example.svg
~~~

The next question concerns evidence. Here each planner got eight direct observations resolving every direction. If an imported rule is wrong in unseen places, a plan can be perfect under that rule and fail on execution. Test whether asking about the uncertain cells that could change the plan helps more than another round of search.
