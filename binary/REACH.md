# Causal Spectrum · CPU experiments 096–100

**Scope of recent results.** [The project comparison](../README.md#which-mathematics-produced-which-result) separates skill-specific systems from the proposed shared model. Experiments 146–152 studied drawing with count-based learners. The exact sharing in 146 affected archive storage. These experiments leave open whether learning parts from consequences improves drawing.

**[152 results · Local repair](../results/152-repair/report.md)** · Two passes reduced wrong dots on damaged human sketches by 29.7% across all ten animals. Only 6 of 800 model drafts changed by at least eight dots, below the required 400. The study stopped before the blind test, so the effect on recognition remains unknown. [Method](REPAIR152.md) · [Review](../desk/astra.md).

**[151 results · Blind recognition](../results/151-blind/report.md)** · One viewer recognized 14/40 unpicked original drawings and 17/30 human sketches. The 21.7-point gap just met the prespecified test (p = 0.0491). The exploratory page map scored 8/30 for the viewer and 20/30 for the computer on those same cards. [Method](BLIND151.md) · [Review](../desk/astra.md).

**[150 results · A slow map improved raw recognition](../results/150-fastslow/report.md)** · The map led all five controls on completed drawings (57.8%). After the near-match penalty, its lead over fixed eight narrowed to 54.3% versus 52.6% and fell short of the agreed consistency test. Nine of ten comparisons passed. [Drawings](../results/150-fastslow/drawings.png) · [Method](FASTSLOW150.md) · [Review and judge check](../desk/astra.md).

**[149 results · Patterns helped at new locations](../results/149-move/report.md)** · Refining a coarse estimate with exact matches reduced next-dot log loss by 4.4% at eligible positions across all ten animals. Seven-dot continuations improved slightly. The judge recognized 370/800 finished drawings, compared with 394 for the local model. [Drawings](../results/149-move/drawings.png) · [Method](MOVE149.md) · [Review](../desk/astra.md).

**[148 results · Which sketches influenced a drawing?](../results/148-influence/report.md)** · Across 25,600 redraws, the locally closer example had more influence in 61.5% of decisive comparisons. There were 2,374 ties among 6,259 comparisons. The effect held for all ten animals even with earlier dots fixed. This traces local influence but leaves copied parts and transfer to new locations open. [See the changes](../results/148-influence/changes.png) · [Method](INFLUENCE148.md) · [Review](../desk/astra.md).

**[147 results · How closely did the model follow its examples?](../results/147-copies/report.md)** · All 9,600 drawings replayed exactly. With eight examples the local model was closer to its training sketches by 6.6 overlap points after human calibration. None of the 800 reached 50% overlap, even after a one-dot shift. All 404 recognized drawings retained credit. Reuse of fragments remains open. [Method](COPIES147.md) · [Review](../desk/astra.md).

**[146 results · Shared strokes improved prediction but hurt drawing](../results/146-pictures/report.md)** · With 32 examples, the nine-animal prior improved next-dot prediction in all ten animals. The judge recognized 236 of 800 drawings versus 344 for local counts. [See the unselected samples](../results/146-pictures/drawings.png). The separate archive test preserved every count and reduced 7.36 GB to 100.46 MB on disk. [Design and code](PICTURES146.md) · [Review](../desk/astra.md).

**[145 results · Prediction and control came apart](../results/145-hangar/report.md)** · On the cart, both sensors stabilized 254/384 starts and 229/384 after a motor change. On Hangar skill 2, history cut action-effect error by 24%, yet the responsive player finished 380/500 versus 407/500 with the [unchanged champion](../results/hangar-selfplay/report.md). Keep that route as the playing baseline. [The next proposed test](CONSEQUENCES145.md#research-decision) changes the goal with the dynamics memory frozen.

**[145 · Action consequences across domains](CONSEQUENCES145.md)** · Predict the next sensory change under different commands. Test cart stabilization under a weaker motor and [harder Hangar](doom/HANGAR145.md) with two corrections and a sensor-based map. Score prediction, control and retained performance separately. [144 results](../results/144-hangar/report.md).

**[144 · Give the champion sensory feedback](doom/HANGAR144.md)** · [Parallel practice](../results/hangar-selfplay/report.md) produced a fixed 544-decision route that won 379 of 500 starts. Learn when to correct that route from recent pictures and stereo sound. Compare against unchanged play and a fixed alternative on 500 fresh starts.

**[143 · When to change course in Hangar](doom/HANGAR143.md)** · The [142 comparison](../results/142-hangar/report.md) finished 0 of 16 fresh starts while repeating the demonstration finished 5. Estimate regions and several possible locations, let the map steer recovery, and learn when a change helps. Compare against both controls on 24 new starts.

**[142 · Building a mental map of Hangar](doom/HANGAR142.md)** · Estimate travel from controls and pixels, revisit landmarks, learn from complete winning paths and plan around repeated circuits. [141](../results/141-hangar/report.md) found 10 winning changes during practice but finished 0 of 16 fresh games. [Connect Four results](../results/spectrum/equiv/report.md) followed the chess handoff.

[Project goals and evidence](../GOALS.md) · [Current research handoff](ROUTES.md) · [126 results](../results/126-inquiry/report.md) · [128 results](../results/128-hybrid/report.md) · [129 results](../results/129-rank/report.md) · [130 CPU results](../results/130-forest/report.md) · [131 results](../results/131-bridge/report.md) · [132 results](../results/132-cross/report.md) · [133 CPU results](../results/133-influence/report.md) · [134 CPU results](../results/134-adaptive/report.md) · [135 CPU results](../results/135-exceptions/report.md) · [136 CPU results](../results/136-selector/report.md) · [137 CPU results](../results/137-allocation/report.md) · [138 CPU results](../results/138-value/report.md)

**[Resume at milestone 5](../ROADMAP.md#where-we-are) · One multimodal predictive world model.** [Chess in the dark](RAIL.md) extended the [trained chess model](ECHO.md) with simulated sight and sound. It [recovered 231/256 eight-turn gaps](../results/spectrum/rail/report.md) before the camera returned. Keep the [contextual selector comparison](RAIL-CHOICE.md), promotion ambiguity, shifted microphones and decoy failures visible. Train from scratch with [contextual equivalence](../docs/context.md), bits and integers, without floating point, gradients, backpropagation or transformers. The [old player](BOARD.md) remains an external comparison.

**[Previous demonstrations and checks](../ROADMAP.md#the-next-build-in-order).** [One controller, two worlds](BRIDGE.md) now shares a learned action reliability predictor across a double pendulum and four lamps. On timing learned only from the other machine, it reached [148/512 swings and 14,468/16,384 light goals](../results/spectrum/bridge/report.md) versus 6 and 13,229 with repeated local practice. Keep the familiar-pattern regressions and the all-local control. The [camera and audio controller](AV.md) now balances the same rig using pixels and stereo with reliable wiring. In the [blackout study](../results/spectrum/av/report.md) it held 256/256 through a 0.4-second outage and shove, 0/256 muted and 48/256 with stereo at 0.8 seconds. [Gravity Lab](GRAVITY.md) now detects a hidden reversal in a median 140 ms and recalls normal gravity in 260 ms with the camera on. The protected normal model [held 128/128 after adaptation](../results/spectrum/gravity/report.md), with 0/128 for frozen feedback. [Diagnostic Lab](IDENTIFY.md) recovered all seven lost drag holds and [identified and controlled 192/192 new changes](../results/spectrum/identify/report.md) versus 190 clean passes with fixed taps and 154 without probing. All three new variants held every fresh trial. The selected movements retained all 128 original gravity successes with slower detection and recall. [Listening Lab](LISTEN.md) adapted to moved microphones and changed tip weights. It [held 183/192 real shoves and 191/192 separate speaker fakes](../results/spectrum/listen/report.md). Only 3/192 exact replays held. Returning to the original setup gave 42/256 holds immediately and 256/256 after 12 visible examples per session. Preserve [sharing](../results/spectrum/share/report.md), [repair](../results/spectrum/repair/report.md), [opponent recall](OPPONENTS.md) and the [CPU comparison](../results/spectrum/duel/report.md) at 30/32 versus 32/32. [Capability plan](../ROADMAP.md#capabilities-to-train)

[Technical research handoff](ROUTES.md) · [138](../results/138-value/report.md) added an integer estimate of how much a reading reveals about a second direction. Errors fell by 0.496% within families and 0.253% in mixed groups against the 136 ranking. Six of ten checks passed. See [one practice decision](../results/138-value/example.svg).

[137](../results/137-allocation/report.md) tested which worlds should receive a fifth observation. The learned ranking beat all six mathematical rules in mixed groups by at least 3.19%. Within families its advantage over disagreement was 0.11%. It passed 8 of 14 checks.

[136](../results/136-selector/report.md) trained a small integer model to decide between two existing decoders. It caught 4 of 522 fallback losses on scattered exceptions and 30 of 126 on new shapes. Two of eight checks missed. See [two practice decisions](../results/136-selector/examples.svg).

[135](../results/135-exceptions/report.md) kept a general rule when exceptions were scattered. Errors fell by 40.23% on single exceptions and 15.06% on scattered ones. A 2.90% increase on compact patches missed the 1% cap. [See the paired example](../results/135-exceptions/clusters.svg).

[134](../results/134-adaptive/report.md) used evidence from both commands to decide when to simulate possible futures. It kept all 1,501 perfect familiar paths from the uncertainty baseline and reduced errors on both streams. See [how one exception can stay hidden](../results/134-adaptive/coverage.svg).

[133](../results/133-influence/report.md) used the 130 model to design a measurement based on when a mistake could change the forecast. It reduced total 16-step errors on both streams, with fewer perfect familiar paths. See [what happens when one direction is reversed](../results/133-influence/pivotal.svg).

[130](../results/130-forest/report.md) extended the forest test to optimize six-grain lines on larger boards and cut forecast errors in both test streams. See the [worked example](../results/130-forest/line.svg). [127](../results/127-anchor/report.md) created a witness when 125 could find none. Two boards sufficed on 31 of 32 primary layouts. With the three-board fallback the model recovered all 96 maps and all 192 paths, including stress controls. See the [illustrated case](../results/127-anchor/boards.svg), [proof](../results/127-anchor/math.md) and [independent replay](../results/127-anchor/replay.json).

**[Continue with CPU experiments 101–105](SCOPE.md).** The five studies are complete on `binary-causal-spectrum`. Their [code, tests and scored records](https://github.com/trapperl/causal-spectrum/commit/fec9e8b136c938f74b76738688bba5c88fa5688b) are saved together. No GPU requests were created. The follow-up questions have been tested in the next batch.

The project goal is a world model that learns what will happen under different actions from observations. The current examples are discrete synthetic worlds with wraparound edges. The learner receives board states and commands. A simulator generates observations and evaluates the forecasts. It supplies no motion equations to the learned predictor. The program still supplies translation symmetry, the set of candidate inputs, and, for 100, a menu of plans and a scoring function.

| Study | Decision | Main finding |
|---|---|---|
| [096 · Whole board](../results/096-whole-board/report.md) | Passed | Searching all 4,096 relative offsets plus the command found every required input for three long jumps. The learned rules transferred to larger boards. |
| [097 · Pruning](../results/097-input-pruning/report.md) | Passed | Validation selected 4, 6 and 8 inputs. The exported predictors occupied 59, 493 and 4,383 bytes. |
| [098 · Hidden jumps](../results/098-hidden-jumps/report.md) | Passed | Eight observed transitions gave 99.87% motion IoU at step 32. Only 17 of 48 paths stayed exactly right. |
| [099 · Conditional inputs](../results/099-conditional-inputs/report.md) | Missed | A new decision graph got 48/48 paths exactly right after paired observations and 32/48 after consecutive observations. |
| [100 · Forecasts and planning](../results/100-forecast-planning/report.md) | Missed | The model picked an optimal plan on 188/192 goals, but only 31/48 forecasts stayed exact over 128 steps. |

## What changed

Experiments 096–098 continue the [095 input discovery study](../results/095-input-discovery/report.md). They select byte positions by integer agreement, then combine votes from successively longer prefixes. In 099 the new model chooses the next question separately within each branch. It can pool two cell symbols when doing so improves the same agreement score. Each leaf predicts the most common observed outcome. Identical subtrees share storage. This changes the prediction mechanism. Both versions are trained without backpropagation. The 138-byte median in 099 measures a serialized prediction graph, excluding the interpreter, training data and work arrays.

Motion IoU is the number of correctly predicted changes divided by the union of actual and predicted changes. In self-fed forecasts a correct change requires both endpoints. An exact path requires every cell to match at every step. Each study has 24 held-out worlds or boards. Paired comparisons use worlds as the units, with a supported gain defined as a mean above two paired standard errors. The two paths per world and eight goals per world are dependent observations.

## Open question

On the same starting board the learner can see both commands. Along one uninterrupted trajectory the second command acts on an already changed board. The [local rule audit](reach_audit.py) found that the 099 models learned from paired outcomes matched all 486 local cases in 24 of 24 worlds. The consecutive version did so in 15 of 24. All 24 consecutive graphs still used exactly the six relevant inputs. Discovering the addresses alone did not ensure that the graph learned every outcome.

**[101, now complete](../results/101-coverage/report.md).** Hold the budget at eight transitions and balance the commands. Compare a continuous stream with unrelated starting boards and paired resets. Within each condition compare the 099 graph with a graph that splits by command first. Check exact local cases and long rollouts on fresh seeds. This would separate the effect of observation coverage from the way the learner groups examples. Continue on CPU for routine work and batch follow-ups. No outstanding Claude Code or 4090 task is needed for these results.

## Check the saved work

From the repository root, use Python with NumPy 2.3.5. The recorded runs used Python 3.12.16. These commands inspect the saved records and rebuild the offline demo without refitting the five studies.

~~~sh
python -m unittest discover -s binary -p 'test_reach_*.py'
for n in 096 097 098 099 100; do
    python binary/reach_run.py "$n" results/"$n"-*/summary.json --audit
done
python binary/reach_audit.py results/099-conditional-inputs/summary.json
python binary/reach_audit.py results/100-forecast-planning/summary.json
python binary/reach_demo.py results/099-conditional-inputs/summary.json Causal-Spectrum-099.html
~~~

Open the HTML locally. Its JavaScript runs the saved graphs from their starting boards and commands. The reference frames are recorded separately for comparison. Custom steering uses only the graph. All 48 recorded paths were checked against the saved prediction and reference hashes.

Each summary binds a result digest, CPU environment, seed, timing, prior suite fingerprint and hashes of the relevant study code. The runner checks the stored evidence and recomputes decisions. The additional audit checks local tables where possible and independently replays 100's final boards and 128-step forecasts. The audit was performed after scoring and does not change the original decisions. Machine timings include overlapping CPU work and are unsuitable for direct comparisons with earlier GPU runs.
