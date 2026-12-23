# Can agreement warn a model that its source changed?

**Yes, in a setting where copying produces unusually long runs of agreement.** A model that temporarily set aside a source after a streak made 390 additional correct predictions in the first 16 decisions after a hidden change. No new feedback from that change had arrived yet. The advantage disappeared when the failing source produced random guesses instead of copies.

This is a standalone CPU experiment. It uses the project's recurring binary memories and the ambiguity studied in [experiment 003](NIGHT.md). It tests how to choose a source over time. [Experiment 004](../requests/004-second-opinion.md) asks how many readings to buy within one case. This study makes no use of either GPU run's results.

[First experiment](revisit-results/revisit.json) · [Follow-up](revisit-results/alert.json) · [Simulator](revisit_world.py) · [Online policy](revisit_policy.py)

## One reading, then wait for the check

Each round draws one of 49 recurring machines from the [memory bank](reuse-results/bank.json) and runs a fresh sequence of 8–28 actions. The primary observation contradicts its stored answer. A fair hidden bit decides which answer is true. Thus the memory and primary observation establish a disagreement but neither is favored. The experiment isolates source selection. It does not measure the quality of the underlying memory.

The model sees three anonymous devices and must select **one** before reading its bit. That bit is its prediction. One device reports the truth with 10% independent error, one copies the primary with 10% independent error, and one guesses randomly. An independent, 10%-noisy check of the truth arrives 16 decisions later. There are no free readings, source labels or switch notifications. All policies first cycle through the devices for 96 rounds.

Each evaluation has 1,024 streams of 1,024 decisions each per condition. Matched conditions reuse the same primary bits, truth, device assignments, switch times and noise draws. A switch occurs between rounds 341 and 681 inclusive, counting from zero. The evaluator uses the same reference time for stable controls. Clean truth only scores held-out performance. All choices during development use agreement with released noisy checks.

## First experiment · how long to trust past performance

The [first search](revisit_bench.py) tried 20 combinations of four feedback windows and five fixed weights on recent agreement with the primary. The model chose **144 rounds of released feedback and zero weight on agreement**. For each device, it ranked past hits $h$ out of $n$ checks by $(h+3)/(n+4)$. The full family also subtracts a weight times a smoothed rate of agreement with the primary in the previous 12 rounds. Integer cross-products compare scores without floating-point division. The 144 rounds include only the device readings actually requested during that period. Less frequently used devices can regain priority when old errors expire.

| Selection rule | Stable sources | Reliable device swaps with copier | Reliable device swaps with guesser |
|---|---:|---:|---:|
| Cycle through all three | 63.43% | 63.16% | 63.45% |
| Freeze the winner after warmup | 89.51% | 50.20% | 50.05% |
| Retain every check forever | 89.97% | 50.06% | 49.95% |
| Keep the last 144 rounds | 89.28% | **79.06%** | **79.39%** |

These are accuracies over the first 256 decisions after the switch or matched reference time. The shorter window improved on lifetime memory in all 1,024 copier-swap streams. It cost 0.69 percentage points when sources stayed stable. Without an immediate signal, the first 16 source choices after each switch were identical to the stable replay.

## Follow-up · does a streak deserve a pause?

The fixed agreement penalty had failed to improve the development score. I then proposed a more selective response. Keep the chosen feedback window, but allow a temporary pause after unusually high agreement. On new development streams, compare doing nothing with requiring 9, 10, 11 or 12 matches to the primary by the same device in the past 12 rounds, then pausing it for 4, 16 or 48 rounds. The [follow-up](revisit_alert.py) selected **12 matches and 16 rounds off**. The model learned those settings from the supplied menu. It did not invent the streak detector. If all devices are paused it falls back to the usual ranking.

On a fixed sequence of 12 independent trials here, the reliable device matches the primary 12 times with probability $0.5^{12}$, about 0.024%. The copying device does so with probability $0.9^{12}$, about 28%. These are probabilities for a fixed window. Repeated checks over a long stream create more chances for a false alarm.

The evaluation used fresh streams, separate from the first experiment.

| Decisions after the copier swap | Recent feedback alone | With the pause |
|---|---:|---:|
| 1–16, before any new checks arrive | 50.41% | **52.79%** |
| 17–32 | 51.92% | **62.12%** |
| 33–64 | 62.25% | 69.27% |
| 65–128 | 83.05% | 84.64% |
| 129–256 | 88.72% | 88.77% |
| All 256 | 79.30% | **81.38%** |

In the first 16 decisions, correct answers rose from 8,259 to 8,649 out of 16,384. The gain was 2.38 percentage points with a paired standard error of 0.22 points across streams. Relative to the matched stable replay, source choices changed before feedback in 394 streams. The pause mostly bought time during recovery. By the final 128 decisions the approaches had converged.

### Where it failed

- When the reliable device became a random guesser, the first-window gain was only 4 correct answers out of 16,384. A guesser and the reliable device both agree with this primary about half the time.
- With stable devices, accuracy over the 256 decisions fell from 89.30% to 89.26%.
- If the delayed check also began copying the primary after the swap, accuracy rose from 50.45% to 57.69%. A feedback loop trained on the wrong signal still performed poorly.
- When every available device copied the primary, both policies stayed near chance.

A streak can be useful here because the primary is deliberately uninformative. With an accurate primary, agreement may be desirable. The next test should vary primary reliability without revealing it to the learner.

## Reproduce

From the repository root with Python 3.12 and NumPy 2.3.5, run the commands below. Development uses 128 paired streams per condition for the first study and 256 for the second, with equal weight on stable and copier-swap cases. The first study uses seeds 620101 and 620102, and the second uses 620201 and 620202. The JSON includes development scores, evaluation counts and paired differences with streams as sampling units.

~~~sh
python binary/revisit_bench.py --out runs/revisit
python binary/revisit_alert.py --out runs/revisit
cmp runs/revisit/revisit.json binary/revisit-results/revisit.json
cmp runs/revisit/alert.json binary/revisit-results/alert.json
python -m unittest discover -s binary -p 'test_revisit*.py' -v
~~~
