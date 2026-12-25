# Run the local Causal Spectrum model

[Roadmap](../ROADMAP.md) · [Model](spectrum.py) · [Integer planner](spectrum_plan.py) · [Environment and demo](spectrum_demo.py) · [Saved run](../results/spectrum/demo.json)

You can now keep more than one world in memory, ask for observations, transfer a relationship between worlds, reject a conflicting rule, plan actions and replay the outcome through one Python interface. This prototype works on the project's 24×24 binary boards. It assumes two commands, wraparound edges, stationary direction fields and access to reset experiments.

## Run it

From the repository root with Python 3.12 and NumPy 2.3.5, run the following. No GPU or network is needed.

~~~sh
python binary/spectrum_demo.py
~~~

To [repair several errors in a borrowed rule](#repair-a-borrowed-rule), run the new repair demo below. To see [when the model asks for evidence](#choose-between-a-reading-and-more-search), run `python binary/spectrum_choice_demo.py`.

To try the exchange in separate processes, use an unused packet path. On two machines, copy only the packet between the two commands. Each machine needs a checkout of this branch and the same Python environment.

~~~sh
python binary/spectrum_demo.py teach peer.csr
python binary/spectrum_demo.py receive peer.csr
~~~

The first command refuses to overwrite a packet. The second can be repeated. The example uses the same default scenario on both machines. Pass the same `--seed` to both commands to try another. The simulator knows the scenario. The model sees probe boards, commands and replies.

## What happened in the saved example

The sender measured two directions at each site of one world. The recipient had its own different world and a new target. The sender's horizontal directions would be wrong for the target. What carries over is the **relationship** between the two directions at each site.

1. The sender learned a 576-bit mask recording where the signs differ. The 113-byte file contains 72 bytes of mask, a nine-byte format identifier and a 32-byte corruption check. It contains no board histories or action sequences. The recipient's earlier mask differs in twelve places.
2. The recipient measured all horizontal directions on the new layout with four reset boards. It considered four vertical boards. Only one distinguished the two proposed rules. The recipient picked it and observed twelve contradictions for its old rule and none for the imported rule.
3. After five boards, 720 signs were measured. The remaining 432 were conditional on the surviving rule. After saving and reloading memory the recipient used it to plan. Both earlier worlds still gave exact 32-step replay on separate starts.
4. Removing the rule made those 432 signs unknown again. Three more observations measured them directly. All matched the earlier inferences. Those extra replies were collected after planning.

Each peer spent eight reset observations on its own earlier world. The recipient spent five on the target before planning, compared with eight for direct coverage. The transfer reuses earlier work. It has an acquisition cost.

| Horizon | Target cells wrong with local table | Target cells wrong with shared rule | Wrong forecast cells with shared rule |
|---|---:|---:|---:|
| 8 | 122 | 0 | 0 |
| 16 | 152 | 0 | 0 |
| 24 | 164 | 0 | 0 |
| 32 | 152 | 108 | 0 |

Target errors compare the executed plan with the requested endpoint. Forecast errors compare predictions with actual execution across the whole path. The 32-step miss is a search failure even though the forecast was exact. The [record](../results/spectrum/demo.json) includes both sets of commands and the work counts.

These are four related goals from **one development trajectory**. The 32-step task ran first. The three shorter checks were added after seeing the miss. Each search restarts with its own final goal and sees no intermediate targets. The comparison uses the [130 table](../results/130-forest/report.md) on identical target readings with the same search budget. The shared model also has a prior rule from the sender. This illustrates the mechanism. It does not establish a general advantage at matched total training cost.

The [follow-up](#give-the-model-more-time) keeps the original results above and tests two ways of improving the plan.

## Use it with your own observations

The following function accepts a callback that resets the environment to a supplied board, applies a command and returns the next board. Set `PYTHONPATH=binary` when importing from the repository root. Boards have shape (24, 24) and contain binary values. Command 0 selects horizontal motion and 1 selects vertical motion.

~~~python
from spectrum import Memory

def learn_target(reset_and_step, start, goal, incoming_packet, old_packet):
    book = Memory()
    world = book.world("target")
    world.offer(old_packet)
    rule_id = world.offer(incoming_packet)
    while (question := world.next_probe(allow_transfer=True)) is not None:
        command, board = question
        reply = reset_and_step(board.copy(), command)
        world.observe(command, board, reply)

    snapshot = world.resolve(allow_transfer=True)
    plan = snapshot.plan(start, goal, steps=32, width=16)
    forecast = snapshot.forecast(start, plan.commands)
    return book.dumps(), rule_id, world.status(), plan, forecast
~~~

* **Measure everything.** Omit `allow_transfer=True` on both calls for direct coverage. Only a fully measured world can call `export_rule()`. Imported predictions cannot be re-exported as evidence.
* **Inspect a decision.** `status()` reports measured, conditional and unknown signs, the selected rule ID and observed contradictions per candidate. `plan.exact` means the forecast reaches the target under the snapshot. Check actual execution separately. A miss cannot prove the goal unreachable.
* **Persist and undo.** Save the bytes returned by `book.dumps()`. Restore them with `Memory.loads(data)`. Call `book.world("target").withdraw(rule_id)` to remove a claim. Resolve a new snapshot after every observation or withdrawal. Old snapshots are detached and do not update automatically.
* **Handle a contradiction.** A new direct measurement that contradicts an earlier direct measurement raises an error before changing the layout. Open a new named layout when the world changes. A contradiction with an imported rule disqualifies that rule for this layout.

## Choose between a reading and more search

Use a live `World` when some directions are unknown. A new decision uses any unique rule that passed the existing transfer checks. It tries one quick plan and can request at most one reset. The [worked example](../results/spectrum/choice/report.md#one-decision-with-and-without-a-faulty-rule) uses the same goal with two different packets.

~~~sh
python binary/spectrum_choice_demo.py
~~~

With the world and callback from the earlier example, use the following call. Supply `reachable=True` only if you know the goal can be reached in exactly that many moves.

~~~python
result = world.pursue(start, goal, 32, reset_and_step, reachable=True)
print(result.decision.action, result.decision.reason)
if result.plan is None:
    print("Need more evidence", result.unresolved)
else:
    print(result.plan.commands, result.plan.distance)
    print("Path certified", result.certified, "Unmeasured dependencies", result.unresolved)
~~~

* **Inspect before asking.** `world.decide(start, goal, 32)` returns an action and reason without a measurement. For `ask`, the query is `(command, board)`. Without a callback, `pursue` returns a pending question and no plan. The callback takes `(board, command)`. It supplies one direct reply, which is saved in this world.
* **Interpret the outcome.** `act` means an exact first prediction, `think` a larger retry and `ask` a proposed reading followed by a smaller retry if needed. `pursue` returns commands. It never executes them on the live system. A missing plan after a reply means the evidence did not support planning. `plan.exact` concerns the predicted endpoint. `certified` means direct measurements suffice for that whole path, which could still miss the goal.
* **Set the tradeoff.** `risk=500` gives equal weight to zero errors and one uniformly placed error in a checked rule. Values are per thousand. `price=1` charges one cell of expected change per question. `credit=2` adds up to two cells in favor of search on a predicted miss. The model uses sensitivity as a proxy. These defaults are assumptions. The [comparison](../results/spectrum/choice/report.md) found no advantage in exact goals over always asking a targeted question.
* **Keep evidence separate.** By default a disqualified rule cannot supply missing measurements. The benchmark explicitly set `allow_exception=True` to test a provisional correction when one error is detected. This only changes the current plan. The rule stays rejected in memory. With several hidden errors, a seemingly good correction may still produce a bad forecast.

## Repair a borrowed rule

Use `World.repair` when a borrowed relationship might contain several mistakes. It shares the first decision with `pursue`. Once a measurement disproves the selected packet, the model can spend the rest of its allowance on direct evidence. It retains the packet as rejected. A second observation that finds no additional errors cannot clear the first contradiction.

Run the worked example from the repository root. The first command learns the missing directions, saves the resulting target memory to a new file and checks the forecast after reloading it. The second builds an offline replay of the same commands under the original and repaired maps.

~~~sh
python binary/spectrum_repair_demo.py --save target.csb > example.json
python binary/spectrum_repair_view.py example.json Rule-Repair.html
~~~

Open the HTML file and choose **First forecast error**. The original forecast diverges at move five and briefly agrees again at six. Under **Which directions were wrong?**, step through the three checks. They find one, zero and five errors respectively. The repaired model predicts all 32 boards correctly and reaches the goal. See the [two 60-world evaluations](../results/spectrum/repair/report.md) for the costs and failures.

To use your own stationary layout, pass the same callback used for `pursue`. Set `reachable=True` only with an independent promise of exact-horizon reachability. The model can then use a proof of impossibility as evidence that an inference is wrong. An unsuccessful search is insufficient.

~~~python
result = world.repair(start, goal, 32, reset_and_step, max_resets=3, reachable=True)
if result.plan is not None:
    print(result.plan.commands, result.plan.distance, result.certified)
if result.pending is not None:
    command, probe = result.pending
    print("A further check is available", command, probe.sum())
print(result.observed, result.conflicts, result.replaced)
~~~

- `observed` counts resets in this call. `conflicts` counts measured disagreements with the selected rule, including an earlier rejection of the only offered packet. `replaced` means this call finished measuring the map after detecting a bad packet.
- `pending` is the next suggested experiment. Omitting the callback lets you inspect the question without authorizing a measurement. With a callback and an exhausted allowance the planner can still return a conditional plan if a plausible map remains. If every packet is rejected and readings are incomplete, it abstains.
- `certified` concerns the whole forecast under all independent assignments of the missing directions. Check `result.plan.exact` separately for whether it predicts the goal. Only a fully measured world can export a new packet.
- To interrupt and resume, save `memory.dumps()`, use `spectrum.Memory.loads(saved)`, retrieve the same named world and call `repair` with the remaining allowance. The book saves observations and rejected claims. The caller tracks the allowance. A new decision may select a different question.

For several independent layouts, `spectrum_repair.repair_batch(tasks, read, reachable=True)` accepts tuples of `(world, start, goal, steps)`. The callback receives `(task_index, board, command)`. Each task needs its own world. The default shared allowance is the number of initial one-reset requests. Supply `budget` to set a different limit. Missing maps and proven contradictions take priority over sensitivity estimates. Each layout can use up to three resets. Results follow the input order. This mode assumes the whole batch is known up front.

## Share two learned rules

Two copies of the same model each measure a different world. A learns a local rule. B sends one 113-byte packet with its rule. On a new layout the two rules can be shifted independently in each column. Apply them in sequence with XOR. Two changes cancel. A chooses one board to distinguish up to 16 combinations per column, then plans 32 moves.

**Try the [recorded example](../results/spectrum/share/xor/example.json)** from the repository root.

~~~sh
python binary/spectrum_share_demo.py Shared-Rules.html
~~~

Open the HTML file. Select **78535002, target 11** in the case selector to see the pair solve a goal both stronger solos missed. All three spent 84 credits over the batch. The pair could afford three additional readings when it detected an unrelated rule. Each solo had one left. The other later win is 78535001, target 10.

Return to the first example, 78535000, target 6. Compare the actual finish side by side, then select **Target only** or **Centralized** on the third board. Press **Remove B’s rule** and **First forecast error**. The page recomputes the forecast locally, keeping the pair's checks and commands fixed. Restore B and replay. The A-alone trial above chose its own checks and commands, with the saved credits available for more measurements. Both stronger solos recovered this goal by keeping tied explanations. The column inspector shows the predictions and the six observed bits used to choose between them.

**Run the two learners separately.** Use empty output folders. Both machines need this checkout, Python 3.12 and NumPy 2.3.5. The benchmark seed selects the same series for the two environment drivers. Neither model receives the seed.

~~~sh
# Sender B
python binary/spectrum_share_check.py teach sender --seed 78535000
# Transfer only sender/rule.csr into an empty receiver/ folder on A.
# Receiver A
python binary/spectrum_share_check.py receive receiver --seed 78535000 --xor
~~~

For one computer, run `mkdir receiver` and `cp sender/rule.csr receiver/` between the two commands. The sender saves its own source in `B.csb`. The receiver saves its source, the received rule and all twelve target memories in `A.csb`. Compare `received.json` with the `pair` entry in the [batch](../results/spectrum/share/xor/batch-78535000.json). The separate receiver cannot count the sender's private storage. The published experiment runs B in another process, charges its CPU time and includes both books.

**Use the [trained memories](../results/spectrum/share/xor/checkpoints.json)** without retraining or opening the hidden world. Run from the repository root with `PYTHONPATH=binary`.

~~~python
import json
from pathlib import Path
import numpy as np
from spectrum_xor import Station

root = Path("results/spectrum/share/xor")
saved = json.loads((root / "checkpoints.json").read_text())
case = json.loads((root / "example.json").read_text())
a, b = [Station.loads(bytes.fromhex(saved[k])) for k in ("A.csb", "B.csb")]
packet = b.book.world("source").export_rule()
assert packet == a.received == bytes.fromhex(saved["rule.csr"])
start = np.array(list(case["start"]), dtype="u1").reshape(24, 24).astype(bool)
commands = tuple(map(int, case["rows"]["pair"]["commands"]))

def replay():
    snapshot, counts = a.recall(case["target"] - 1)
    forecast = snapshot.forecast(start, commands)
    return int((counts == 1).sum()), forecast

before, path = replay()
a.withdraw()
after, changed = replay()
print(before, after, int((path != changed).sum()))
a.offer(packet)
assert np.array_equal(replay()[1], path)
~~~

`Station` saves observations, so choose the matching interpreter when reopening a book. Use `spectrum_share.Station` for columns taken from one source, and `spectrum_xor.Station` for columns that compose two. Only directly measured sources can be exported. An unambiguous fit is conditional on the proposed rule family. The [report](../results/spectrum/share/report.md) includes the first test that missed its mark, both cost ledgers, the stronger controls and reproduction instructions.

## Give the model more time

For a new 32-step task, use `snapshot.guided(...)` with the snapshot and boards from the example above. It accepts 1–32 moves. The first result is the usual width-16 plan. A second request spends the retry allowance only if the first prediction missed. Use the first result alone for a quick decision.

~~~python
answers = snapshot.guided(start, goal, steps=32)
first = next(answers)
best = next(answers, first)
forecast = snapshot.forecast(start, best.commands)
~~~

The [guided search](spectrum_guided.py) rejects paths that overfill closed regions and works backward from the goal to rule out impossible endings. It ranks the remaining paths by simulating 64 balanced futures in parallel and comparing cells and nearby regions with the target. Spare work goes toward editing a promising sequence. Each replacement must improve the predicted endpoint and pass replay through the original graph.

On [32 new worlds](../results/spectrum/guided.md) it reached **30 goals**. The wider retry reached 13 within the same CPU allowance and 14 including a late answer. Both used complete measurements. On a conditional map, an exact prediction still depends on the imported rule. The iterator caps work and lets you stop between results. Its `expanded` count includes all 64 simulated lanes per packed update.

### Reproduce the wider control

Use `snapshot.widen(...)` for the earlier strategy. It gives the usual width-16 plan first. If it missed the predicted goal, requesting the next result tries width 48. The iterator keeps the earlier plan unless the new one is strictly closer to the goal. It stops after an exact first answer. You can skip the extra work by using only the first result.

~~~python
answers = snapshot.widen(start, goal, steps=32)
first = next(answers)
best = next(answers, first)
forecast = snapshot.forecast(start, best.commands)
~~~

On [the previous 32 goals](../results/spectrum/planning.md) this raised the exact count from 5 to 12 at about 3.8 times the total CPU cost. It still missed the original worked example. The alternative below solved that example but reached just 5 of 32 on new worlds. The two retries were tested separately. The original `snapshot.plan(...)` and demo remain unchanged.

### Try a different beginning and ending

With the same snapshot, start and target as above, `snapshot.search(...)` gives you the original answer first. Ask for another result only if you have time for a retry.

~~~python
plans = snapshot.search(start, goal, steps=32, retries=1)
first = next(plans)
best = next(plans, first)  # An exact first answer ends the search.
print(first.distance, best.distance, best.commands)
~~~

The iterator accepts 4–32 moves and up to 64 retries. It stops at an exact prediction or when it runs out of pairs to try. A retry replaces the plan only for a strict improvement in predicted errors. Every replacement is checked by replaying its actions through the original graph. If the snapshot is wrong, the better forecast may still produce a worse real outcome.

For 32 moves, the [retry](spectrum_refine.py) separately scores all 256 beginnings of length eight and all 256 endings of length eight. It imagines 32 histories or continuations per candidate. An integer log score rewards candidates that often put each cell in its requested state. It tries pairs in order of their combined score. For each pair it checks **all 65,536 ways to fill the middle 16 moves**, using one 32-bit word per 24-cell row. This can recover routes the first search discarded. There is no guarantee that the best beginning and ending work together.

`expanded` counts cumulative graph transitions, including sampling and verification. It excludes the first planner’s approximate projections. The time for one retry varies by machine and horizon. The caller can stop between results. The [comparison](../results/spectrum/planning.md) reports actual CPU costs and the alternatives tested.

## What is assumed

The model uses [130's readout](read130.py), [graph 110](../results/110-probes/report.md) and a supplied hypothesis that the two commands can share a per-site XOR relation across layouts. It learns the contents of the mask. It cannot establish that a different world follows it everywhere from a partial check. The example deliberately plants this relationship. The checksum can detect corrupted bytes. It cannot verify the truth or origin of a claim.

The model partitions each axis into four readable stripes. On the second axis it maximizes the number of ordered candidate pairs whose predicted replies differ. If n candidates fall into reply groups of sizes nᵢ, the number separated is n² − Σ nᵢ². Using a surviving candidate requires an entire measured axis, at least 144 paired sites and a unique consistent rule. A wrong rule can still pass if its exceptions lie elsewhere. A [test](test_spectrum.py) demonstrates this failure and recovery.

## Arithmetic and limits

The planner uses the learned transition graph for the actual moves. It merges equal boards at the same depth and ranks unfinished paths by projecting occupancy in units of 1/4,096. A move transfers mass only if its source is occupied, its destination is vacant and a competing origin is absent. The projection treats these events as independent and the two commands as equally likely. It subtracts and adds the same rounded mass. Products are bounded by 2³⁶. An integer log-loss table ranks the projected boards. Its maximum summed cost is 576 × 64 × 12. Search keeps 16 states by default. It can discard all successful prefixes.

The active learner, rule updates, forecasts, ranking and planning use integer or Boolean operations. Historical training and the rest of the repository still need separate arithmetic audits. The saved sender and receiver memories use 664 and 1,579 bytes respectively. They exclude the interpreter, graph, comparison table and search workspace. One fresh Linux x86-64 process took 2.18 seconds and peaked at 33.8 MiB resident memory for the complete demo, including imports, simulation, both planners and checks. This is a single run on an AMD EPYC 9V74 host with Python 3.12.16, NumPy 2.3.5 and one thread for numerical libraries.

## Verify

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_spectrum*.py'
python binary/spectrum_demo.py | cmp - results/spectrum/demo.json
~~~

The tests include separate sender and recipient processes, a late counterexample to a proposed rule, independent simulator replay, a small exhaustive search, memory corruption checks, conservation and refusal to treat inferred signs as observations.
