# 009 · Mystery Machine

Can a learner work out the controls, remember what it found and repair just the rule that stops working?

## Watch one learner

Open [mystery-machine.html](mystery-machine.html) from a local checkout in a modern browser. The page has no external dependencies. GitHub's file page shows the source. The simulation runs locally, even if the batch job has finished.

- Watch the forecast **before** each press. A question mark means the surviving rules disagree. Lamps and switches are displayed low bit first. The decimal display runs from 00 to 15.
- Pause, step, change speed, flip switches or press A–D. Select a cell in the rule map to see what remains possible. The trace and experiment log show the observations. Save log exports up to 120 recent events.
- At press 32 the demo reconstructs the learner from saved state. At 48 the machine changes one rule without telling the learner. Watch for a wrong forecast, followed by new tests. At 64 it tries a two-press goal on a copy and pauses. You can restart from memory, change a rule or try another target at any time.
- Browser storage, when available, keeps the latest machine and evidence across reloads. A restored session starts paused. New machine draws another wiring. Forget rules resets the learner on the current machine.
- Ask the learner can explain a cell such as B2, the next test, a change or progress. Its default answers are generated directly from the learner's state.

### Local batch monitor and optional language model

On the computer running the experiment, in the **same checkout** as the output directory, start the optional viewer in a separate terminal.

~~~sh
python binary/machine_watch.py
~~~

Open [the local viewer](http://127.0.0.1:8765) and select **GPU monitor**. It polls the local `runs/009-mystery-machine/live.json` every 1.5 seconds. It shows smoke, timing and cumulative results after each completed block. The single interactive machine and the batch study run independently. An online copy cannot see the local GPU.

For a CPU pilot add `--out runs/machine-pilot`. For open-ended explanations, optionally add `--ollama-model INSTALLED_NAME` with an existing local Ollama service on port 11434. Only this option sends the question, recent conversation and visible evidence to the local model. Its answers may be wrong. It has no action channel. The viewer binds to loopback. The runner starts no server and needs no language model.

## What is learned

Each of four buttons has four unknown toggle rules. A rule is any Boolean function of at most two of the four switches. Deduplicating all pairwise truth tables leaves 70 possibilities per unit. Given switch mask x, button b and lamp state s, the next state is s XOR the four-bit response at 16b + x. A repeated press at the same settings reverses the first.

For a lamp with n remaining rules and y votes to toggle, y(n−y) counts disagreeing pairs. Sum this over that button's lamps, maximize it over the 64 controls and break ties by the lowest action number. Only unanimous votes count as predictions. Each observed change removes incompatible rules. If none survive, local repair reopens only the affected unit and filters it using the new reading. Once all 16 units are singletons, cycle through the controls to check memory. No audit result or hidden rule ID guides the learner.

## Batch design

Compare the same machines under stable wiring and after complementing one randomly chosen rule. At 48 presses, serialize and restore the candidate sets and lamps. Leave 16 more presses to detect and recover. The demo's earlier restart makes the restart and change easier to see separately.

| Policy | Probe | On contradiction |
| --- | --- | --- |
| local | Disagreeing pairs | Reset affected units |
| global | Same | Reset the whole machine |
| frozen | Same | Retain the old candidates for conflicting units |
| random | Uniform until solved | Local repair |

Record online accuracy among known bits, coverage, the entire 256-bit response audit, never-pressed controls and exact recovery. Detection counts the first incorrect known bit. Detection and recovery times are capped at the window length. Stable, already solved machines need zero recovery probes.

After the last press, start from all lamps off. Choose uniformly among valid witnesses consisting of one switch setting and two distinct buttons whose combined response is nonzero and unavailable with one press at that setting. Give the learner just the setting and target. It must use two fully known responses or abstain. Score actual success without feedback. Conditional goal rates exclude machines without a witness. Paired success gains include every drawn machine.

The main tests are exact recovery after drift against global reset and initial probe savings against random probing. Use matched blocks as independent units. Require both gains above two block standard errors. Inspect wrong known bits, stable controls and goal performance as well. With only 16 recovery presses global reset is severely constrained. This tests localized repair under a short budget. The noiseless bank contains the true rules by construction. Success does not establish general rule discovery or reliability under sensor faults.

## Reproduce

Run from the repository root with Python and NumPy 2.3.5. CUDA and Node checks run when available. Use a fresh output directory.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_machine*.py'
python binary/machine_run.py --profile pilot --stage smoke --out runs/machine-pilot
python binary/machine_run.py --profile pilot --stage full --out runs/machine-pilot
python binary/machine_verify.py --summary runs/machine-pilot/summary.json --indices 0 1
~~~

The [CPU reference](machine-results/cpu.json) uses 8 machines at 1099800. The browser parity test uses the same generated machines as Python and compares all 64 decisions, known masks, predictions, readings and conflicts. The two-block pilot command above is a small runner check.

The separate [development pilot](machine-results/pilot.json) used `machine_experiment.block(base, 256)` at 1098100 and 1098200, accumulated with `blank`, `accumulate` and `summarize`. Local repair learned all 512 machines, averaging 28.47 presses initially, 2.55 to detect a change and 7.77 from change to full recovery. Under drift, exact recovery was 100% local, 0% global, 0% frozen and 1.17% random. Goal success was 100%, 12.11%, 51.17% and 60.16% respectively. These are development measurements. The separate [4090 request](../requests/009-mystery-machine.md) fixes the evaluation seeds and limits.
