# Causal Spectrum · CPU experiments 101–105

**Resume here.** 101–105 are complete on `binary-causal-spectrum`. All five used CPU. No requests were sent to Claude Code or the 4090. The next proposed study is 106. Check the branch for later work before numbering a new study. The [previous handoff](REACH.md) explains the switch from integer prefix voting to the conditional graphs in 099.

## What worked

The key change in [102](scope_state.py) is to ask two questions before learning which neighbors to inspect. What command is being applied? What occupies this cell now? Each resulting group learns its own integer decision graph from observed transitions. No stride, jump length or equations of motion enter the fit. The model still receives a 13 × 13 window, a binary command and a shared rule across all cells. Training and prediction use integer counts and lookups without backpropagation.

| Study | Overall | Main result |
|---|---|---|
| [101 · Observation coverage](../results/101-coverage/report.md) | Missed | With the command first, a continuous stream gave 22/48 exact paths. Independent starts and paired resets each gave 48/48. |
| [102 · Current state and command](../results/102-state/report.md) | Passed | With the two supplied questions, 48/48 exact 128-step paths from a continuous stream, versus 24/48 for the original graph on the same data. |
| [103 · Jump lengths](../results/103-range/report.md) | Missed | The command-only change yielded 20, 8 and 20 exact paths out of 24 for one-, two- and three-stride jumps. More observations sometimes hurt. |
| [104 · Competing objectives](../results/104-plans/report.md) | Missed | On dense boards the command-only graph selected 157/192 optimal plans. The original graph selected 178. |
| [105 · Dense-board transfer](../results/105-transfer/report.md) | Passed | The two-question graph predicted 3,072/3,072 final boards and chose an optimal plan on 384/384 goals, including all 149 with only one best plan. |

The 103 and 104 studies tested the command-first proposal independently of 102. The comparison for the two-question graph is within 102 and 105. Comparing totals directly between different studies would mix changes in learners, seeds and tasks.

## How far the result goes

In 105 each of 24 independently drawn worlds provided the same calibration and test conditions to the two jump lengths. Each world and length had its own learned graph. The sampled worlds contained nine distinct strides. The median serialized graphs occupied 90 and 122 bytes. This excludes the interpreter, training examples and working arrays. The eight uninterrupted 64 × 64 transitions provided 32,768 labels per fit. During evaluation the model used its own predictions. A supplied planner searched all 64 permitted 12-step plans and ranked final boards by grains in a target tile minus grains in a protected tile.

[Independent replay](scope_replay.py) reproduced all 105 final boards, decisions and scores from the stored candidate graphs after scoring. It evaluates the graphs directly with separate plan states, without training, shared prefixes or the temporary lookup compiled for speed. A different transition implementation supplies the reference. The scalar audit checked all 486 local inputs per two-stride graph and all 4,374 per three-stride graph. All 48 fitted candidate graphs matched every local case. See the [replay counts](../results/105-transfer/replay.json). The planner and the fixed choice of the first two questions are supplied. These results apply to the synthetic translation-invariant dynamics studied here.

Exact paths require every cell at every step. An exact endpoint only requires the final board. Motion IoU counts correctly predicted changes divided by the union of actual and predicted changes, requiring both endpoints of a transition to match for credit. Gains use within-world contrasts, with support above two paired standard errors. Multiple paths, lengths and goals in a world are correlated. A study passes only when all its required checks pass.

## Check the batch

Run these commands from the project root with Python and NumPy. The measured environment was Python 3.12.16 and NumPy 2.3.5. The source and result fingerprints are part of each record. The audit verifies the recorded evidence and recomputes decisions. The separate replay performs additional checks on 105.

~~~sh
python -m unittest discover -s binary -p 'test_scope*.py'
for f in results/10[1-5]-*; do
    python binary/scope_run.py "$f" --audit
done
python binary/scope_replay.py
~~~

The 22 tests passed. Full seeds are 20100000 through 20500000 in increments of 100000. To reproduce a study into a new directory, use its numbered folder name, for example `python binary/scope_run.py runs/105-transfer`. Add `--pilot` for development seeds. The runner refuses to overwrite a record. Timings overlap with other CPU work.

## Proposed next study

**106 is unrun.** Check whether the benefit survives when one graph must handle several kinds of motion in the same scene. Use mixed regions without a supplied material map, require motion across boundaries, and report interior and boundary errors separately. Compare the 102 graph against 099, a single-rule control and a diagnostic given the true region identity. Keep the learner and simulator separate, use new seeds, and commit the result even on a miss.
