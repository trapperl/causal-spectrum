# Two models sharing a rule · Milestone 4, step 4

**Sharing paid off twice when the learned rules stopped working.** On batch 78535002, layout 11, the pair and both improved solo learners each spent **84 credits** for twelve 32-move challenges. The pair finished with all 144 pieces in place. A missed by 156 cells and B by 150. The learner that skipped both training histories missed by 178. One learner given both histories also solved it.

[Run the offline replay](../../../binary/SPECTRUM.md#share-two-learned-rules) · [Trained memories](xor/checkpoints.json) · [First protocol](protocol.md) · [Second protocol](xor/protocol.md) · [Roadmap](../../../ROADMAP.md)

## Where the difference came from

A and B trained separately. Each used eight resets to learn where a board's horizontal and vertical signs differ. B sent A that 576-bit relation, a format tag and an integrity check, 113 bytes altogether. A had to decide which pieces applied. The sender ran in a separate process on the same CPU host. We also reran the example from two separate directories, moving only the packet before planning. The commands and scores matched for all twelve layouts. The procedure can run on two machines. Physical network latency was outside the experiment.

The second task family asks A to combine two changes per column. Each learned column can shift down 0, 6, 12 or 18 places, wrapping at the bottom. A change flips the direction. Two changes cancel. Given horizontal signs H, the candidate vertical signs are H XOR shifted A XOR shifted B. The model learns both masks and tests the offsets. We supplied the composition law, shifts, dynamics, reset mechanism and the promise that each goal is reachable.

Four resets measure H. For each column, the learner seeks six nonadjacent sites that distinguish up to 16 predictions. One vertical reset reads all 144 selected sites. A contradiction, ambiguity or proof of unreachability can trigger up to three extra resets from the batch reserve. All methods can learn from fully measured previous layouts. They must commit to their actions before the independent simulator reports results.

| Replay | Pair’s extra readings available | Improved A / B available | Pair used on this layout | Final cell errors, pair / A / B / target only |
|---|---:|---:|---:|---:|
| [78535000, #6](xor/batch-78535000.json), rules compose | 3 | 7 / 7 | 5 | 0 / 0 / 0 / 0 |
| [78535001, #10](xor/batch-78535001.json), unrelated law | 6 | 1 / 1 | 8 | 0 / 142 / 146 / 188 |
| [78535002, #11](xor/batch-78535002.json), unrelated law | 3 | 1 / 1 | 8 | 0 / 156 / 150 / 178 |

Reserves are after providing for the first five readings on every remaining layout. Errors count differing occupied or empty cells. One displaced piece can contribute two errors.

On the first example the pair correctly predicted every cell on all 32 moves. Withdrawing B while holding the commands, check and earlier direct observations fixed left only four of 24 columns with a unique fit. The first disagreement came at move two and the final forecast missed by 178 cells. Reinstating B restored the exact forecast. The original solo policies each missed by 102 cells with their own readings and plans. **Both improved solos solved it.**

On the two later examples the pair correctly rejected the shared predictions. Earlier savings paid for three extra readings, enough to measure every remaining sign. The improved solos could afford one each. On #11, the pair spent 16 credits on training, two on transmission and 66 on targets. Each improved solo spent eight on training and 76 on targets. Recorded batch CPU was 5.72 seconds for the pair, 11.70 for A and 22.78 for B. These are single runs. On #10 the pair spent 81 credits and the solos 84. The same goal could be solved by spending eight readings on it in isolation. The advantage depended on a sequence of tasks and the tested allocation policies.

## First test · choose one rule in each column

We [froze this test](https://github.com/trapperl/causal-spectrum/commit/bd0faed93d5b83a7c5991ff70b2b02eb73d965a7) before fresh scoring. There were **zero** qualifying examples. The pair beat both trained solos together on two changed layouts, but fully measured each of them. The target-only and centralized learners solved exactly the same goals as the pair. The [summary](summary.json) includes every condition, win, loss and memory size.

| Method | Goals | Exact winning paths | Wrong paths | Unresolved | False transfers | Credits / 420 | CPU s | Retry updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair | 43 | 43 | 0 | 3 | 0 | 420 | 161.48 | 782,062 |
| A | 37 | 36 | 10 | 10 | 0 | 420 | 150.94 | 689,514 |
| B | 39 | 38 | 8 | 8 | 0 | 420 | 140.67 | 725,888 |
| Silent pair | 8 | 8 | 50 | 50 | 0 | 420 | 97.35 | 146,230 |
| Target only | 43 | 43 | 0 | 1 | 0 | 408 | 146.31 | 782,062 |
| Centralized | 43 | 43 | 0 | 3 | 0 | 414 | 135.17 | 782,062 |

## Second test · compose two rules in every column

After the first result we [froze a separate test](https://github.com/trapperl/causal-spectrum/commit/74fb7125d7b2226a3b811506cab911091f1b9a10) on new seeds. Keep the two studies separate. This one changes the environment and how the model reasons about missing knowledge.

| Method | Goals | Exact winning paths | Wrong paths | Unresolved | False transfers | Credits / 420 | CPU s | Retry updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair | **46** | 46 | 2 | 0 | 2 | 414 | 56.56 | 746,086 |
| A | 24 | 18 | 35 | 34 | 1 | 420 | 54.70 | 469,531 |
| B | 24 | 18 | 35 | 34 | 1 | 420 | 41.59 | 469,531 |
| Silent pair | 7 | 7 | 50 | 50 | 0 | 420 | 29.76 | 134,581 |
| Target only | 44 | 44 | 4 | 3 | 1 | 420 | 56.39 | 733,263 |
| Centralized | **46** | 46 | 2 | 0 | 2 | 404 | 48.37 | 746,086 |
| A keeping ties, follow-up | 45 | 45 | 3 | 2 | 1 | 414 | 115.22 | 731,453 |
| B keeping ties, follow-up | 43 | 43 | 5 | 3 | 2 | 415 | 116.45 | 731,085 |

The pair reached 10, 11, 9, 8 and 8 goals per batch. There are **five independent training histories**, each with twelve dependent outcomes. The original criterion passed on [20 clean combinations](xor/summary.json), with 6, 3, 2, 4 and 5 per batch. Removing either original rule spoiled each of those forecasts. The pair gained 23 goals over each original solo and lost one. The target-only learner solved all 20, with no losses to the pair on clean combinations. A single learner with access to both histories duplicated the pair's result for ten fewer credits.

**Stronger solos after scoring.** The original solos made identical decisions. A single source plus two distinct past target patterns can imply two equally plausible missing rules. The original policy fell back to directly measured patterns when votes tied. We therefore [retested both solos](xor/ties.json) on the same data, keeping every leading candidate supported by at least two distinct patterns. The vertical check can distinguish those candidates. A gained 22 goals and lost one. B gained 20 and lost one. Both recovered all 20 originally qualifying examples. This is a follow-up on seen tasks. It shows how strongly the conclusion depends on the solo inference policy.

Against improved A the pair won two and lost one. Against improved B it won three and lost none. The two wins shared across all solo comparisons were on unrelated layouts. No clean combination remained exclusive. We have evidence for saving scarce observations and adapting later. A general advantage for distributed learning remains open.

## Failure, memory and cost checks

- On the second test the pair learned all 50 clean maps and reached 42 goals. It fully measured all five unrelated laws and reached two. Of five layouts with six changed signs it fully measured three and reached two. On 78535001 #9 and 78535004 #8 a unique fit was wrong by 26 and 6 directions. Both forecasts failed. Improved A solved the first of those. This remains a failure of checking a transferred rule.
- A wrong path differs from execution at any step, including paths missing the goal. An unresolved reading means the strict policy would abstain. The experiment still counted actual successes from forced guesses. A false transfer means accepting a map containing any wrong direction. A correct whole path does not certify the map.
- Combined learned storage grew from 1,414 to 9,029 bytes per pair including the packet and all twelve targets. A or B alone grew from 707 to 8,209, the silent pair from 1,414 to 8,916, target only from 85 to 7,586 and centralized from 1,330 to 8,832. These are serialized memories. The largest reported worker peak was about 40.5 MiB. Worker peaks include earlier jobs in that worker and exclude the separate sender's peak.
- All 720 primary forecasts survived reload, including erroneous ones. Both original source skills replayed correctly for every pair. Withdrawing B changed 50 forecasts in the first study and 52 in the second. It removed unique support for 9,702 and 20,718 unmeasured directions respectively. Reinstalling B restored byte-identical memories. Direct measurements survived withdrawal.
- Each twelve-layout run has 84 credits. One reset returns a 72-byte packed board. We charged one credit per started 72 transmitted bytes. The 113-byte message therefore cost two. This exchange rate is a modeling choice. Separately each method has 90 CPU seconds per batch, one width-16 search per goal and at most one width-24 retry with 17,920 ranking updates. Unused resources expire. Actual work differs. The pair includes the sender subprocess. Test generation, independent scoring and post-run audits are outside online CPU time. Raw [first timings](timing.json) and [second timings](xor/timing.json) are environment-specific. The two runs varied considerably in speed. Avoid inferring a hardware speedup.

## Reproduce

Use Python 3.12 and NumPy 2.3.5 from the repository root. Output paths must be new. Scoring runs B separately. The review repeats only the evidence checks and selection. Timing can vary. Keep the CPU ceiling in force.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python binary/spectrum_share_check.py score out/mix --workers 3
python binary/spectrum_share_review.py out/mix
python binary/spectrum_share_check.py score out/xor --workers 3 --xor
python binary/spectrum_share_review.py out/xor --xor
python binary/spectrum_share_ties.py out/xor
python binary/spectrum_share_demo.py Shared-Rules.html --root out/xor
python -m unittest discover -s binary -p 'test_spectrum*.py'
~~~

To export the first replay's trained checkpoints, follow the [two-process instructions](../../../binary/SPECTRUM.md#share-two-learned-rules). After the receiver has finished, collect its files and B.csb into one audit folder. Run `python binary/spectrum_share_review.py out/xor --xor --export audit`. The exporter checks that the separately run receiver reproduced the full scored batch and that B's original book generated the received rule. The [earlier transformer comparison](../duel/report.md) remains separate.
