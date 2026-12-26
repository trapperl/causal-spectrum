# Causal Spectrum roadmap

**The goal is a trained local model that learns from seeing, hearing, reading and acting.** Show it a situation. Ask what it sees, what could happen next and what it would do to change the outcome. Let it try, remember what worked and teach a second model. The [eleven goals](GOALS.md) still define success.

[Run the first integrated model](binary/SPECTRUM.md) · [See the saved demonstration](results/spectrum/demo.json) · [Review prior evidence](binary/ROUTES.md)

## Where we are

**Milestone 5 of 6 · Broaden the model's skills.** We have a local prototype, a planning benchmark, a CPU comparison and tests of retaining and sharing skills. The two-machine controller and its perception tests give us a working embodiment demo. Keep the pendulum as a regression test. The larger question is whether the model's learning and planning methods transfer across tasks. [Independent discovery](#build-order) remains milestone 6.

**Now playable · [Chess Lab](binary/BOARD.md).** Predict a move in a held-out human game, reveal the next board, take over as either color or compare the two trained players. Imitation learned from 196,121 moves in 3,052 games. After 2,048 self-play games, the player [scored 337.5/512 versus 304/512](results/spectrum/board/report.md) on the same openings and opponents without search. Scores with search rose from 383.5 to 413.5. The chess rules and board representation are supplied. This is a separate player trained from move records.

**Proposed next demo · Let the player keep learning.** Start with the saved full-game model. Let someone run another round of practice with the current player on both sides, save it and resume after restarting. Compare against the frozen original and the preceding version on fresh openings with both colors. Keep the older policies available, and show when practice makes play or human prediction worse. The current lab tests one round of self-play and uses frozen weights during play.

The other [planned capabilities](#capabilities-to-train) remain in scope, including language, image understanding and generation, and playing a video game. Return to pendulum development when a shared change needs a test of retained skills or addresses a concrete failure that matters in another environment.

## Working demonstrations

**Try [Chess Lab](binary/BOARD.md).** Choose **Model match** and **Start match** for a complete game ending in 24…Qf1#. Switch colors, play against either model or reveal what a human actually played.

**Try [Listening Lab](binary/LISTEN.md).** Move the microphones, change the tip weight and hide the camera. Compare a real impact with sound from a second source and a byte-for-byte replay. Hear what reached the controller and watch it decide whether to act.

**Try [Diagnostic Lab](binary/IDENTIFY.md).** Watch the controller move the pendulum to work out whether the motor, joint friction or tip weight changed. Replay the first friction failure alongside the new controller and follow both through the return to normal.

**Try [Gravity Lab](binary/GRAVITY.md).** Reverse gravity on the double pendulum without giving the controller the new setting. Inspect the first sign change, the return to normal and a later shove. Compare the same situation with the gravity estimate frozen.

**Try [Balance through a camera blackout](binary/AV.md).** Swing up a double pendulum using pixels and audio. Cover its camera, strike either link and replay the same hit with the sound muted or the microphones reversed.

**Try [One controller, two worlds](binary/BRIDGE.md).** Swing up a double pendulum, shove it, change a four-light goal and replay the same session with and without experience from the other machine. The [single-link lab](binary/BODY.md) still covers vision, sound, next-byte captions and image prediction.

**[Milestone 3 result](results/spectrum/duel/report.md)** · On 32 fresh 32-move goals, Causal Spectrum reached 30 and the planner with a trained transformer reached 32. The fixed integer planner used 35.3% less CPU time than the primary neural run. The two-world accuracy gap was inconclusive. The comparison holds the motion model and search machinery fixed.

**Milestone 4 · Step 4 tested with limits.** [Replay two models sharing a rule](binary/SPECTRUM.md#share-two-learned-rules). On [60 new 32-move goals](results/spectrum/share/report.md), the pair reached 46. Improved solos reached 45 and 43. Learning only on new layouts reached 44. One learner with both histories tied at 46. The pair won twice against every solo by saving enough readings to measure a later layout when its borrowed rule failed.

**Milestone 5 · Shared control tested.** When a fault had been seen only on the other machine, the [adaptive controller](results/spectrum/bridge/report.md) settled 148/512 swings versus 6 with repeated local practice. It reached 14,468/16,384 lamp goals versus 13,229. A model given all four fault patterns locally reached 174 and 14,474. The shared skill is estimating whether commands will reverse. Each machine still has its own learned dynamics.

**Milestone 5 · Perception tested in simulation.** The [trained two-link model](results/spectrum/av/report.md) stayed balanced on 256/256 fresh starts through a 0.4-second camera outage and shove. Muting the knock lost every hold. At 0.6 seconds stereo held 168, at 0.8 seconds 48. The microphones give strong designed cues. The test assumes a fixed payload and reliable commands.

**Milestone 5 · [Hidden gravity changes tested](results/spectrum/gravity/report.md).** From camera observations and motor commands, the controller detected reversal in a median 140 ms, confirmed the strength in 280 ms and recalled its exact normal setting in 260 ms after gravity returned. All 128 passed through the final shove. The frozen model lost every hold. Without small test movements the adaptive controller still balanced 128 times, but passed the combined identification and recall test 64 times. The original model stays protected by design.

**Milestone 5 · [Hidden motor, drag and payload changes tested](results/spectrum/identify/report.md).** The controller recovered all seven earlier drag failures and held 192/192 fresh trials versus 180/192 for Gravity Lab. Without test movements it still held all 192, but identified the change and returned cleanly in 154. Fixed taps reached 190 and selected movements reached 192. The difference between the two probing methods was inconclusive (two block wins, zero losses, 62 ties, p = .50). All 128 previous reversal and return trials still passed. Median reversal detection slowed from 140 to 180 ms and recall from 260 to 340 ms.

**Milestone 5 · [Learning when to trust stereo](results/spectrum/listen/report.md).** Across 24 changed setups, visible practice raised completed holds from 40 to 183 of 192 real shoves and from 44 to 191 of 192 separate-speaker decoys. Exact copies still fooled the adaptive model in 191/192 cases. On return, the latest calibration held 42/256. Twelve visible examples per session brought back the original 256/256 without refitting. One heavy setup was mistaken for the original, causing eight lost real holds. Keep this result and the exact-copy failure visible.

## Build order

| Milestone | What someone can do | Evidence needed to move on |
|---|---|---|
| **1 · A working local model** · Prototype working | Learn a layout, save it, reload it, ask a question, exchange a rule, plan and replay. | The [single-command demo](binary/SPECTRUM.md#run-it) and the two-process exchange agree. Conflicting observations leave memory intact. A withdrawn claim leaves no invented measurements. |
| **2 · Reliable planning** · Measured maps tested | Give a start, target, horizon and compute budget. Get actions and a forecast. Inspect where a miss came from. | Solve the recorded 32-step miss without seeing its generating actions. On fresh worlds improve exact 32-step goals at matched work against the frozen planner. Preserve previously solved cases and report the cost of retries. |
| **3 · A fair CPU comparison** · [Scored](results/spectrum/duel/report.md) | Run Causal Spectrum and a strong transformer on exactly the same tasks. | Publish a reproducible win, tie or loss under the [comparison contract](#comparison-contract). Include the whole running system, training cost and an integer arithmetic audit. |
| **4 · Knowledge that survives change** · [Tested with limits](results/spectrum/share/report.md) | Learn a new rule during operation, use it on another layout, recover from a bad import and return to earlier work after restart. | Test the two-computer demonstration on fresh layouts, including changed laws and no valid sender. Show a combined success neither model achieved alone at equal total cost. Report false transfers, abstentions, memory growth and old-task regressions. |
| **5 · A second useful environment** · **Current priority** | Feed in a different stream of states, actions and outcomes through the same interface. Set a goal without editing the planner. | Connect the [pendulum](binary/BODY.md) and [button-and-lamp system](binary/WORLD.md) through a common interface. Test a recorded workflow and the [capabilities below](#capabilities-to-train). Keep earlier tasks passing and measure decisions improved on unseen sessions. |
| **6 · Independent discovery** | See the model propose a simpler rule or computation, look for a counterexample and share it if it survives. | Compare the candidate with a trusted calculation. Save assumptions, failures, exact work saved and a recipient's independent replay. Distinguish learned discoveries from algorithms supplied in code. |

**What self-play showed.** On the [rook endgame](binary/PRACTICE-CHESS.md), White improved from 90 to 143 mates after 512 practice episodes but fell to 136 after 4,096. On [full chess](results/spectrum/board/report.md), the practiced player won 89, drew 93 and lost 74 against its imitation predecessor without search. Most of the overall point gain came against a separate capture heuristic. The next question is whether gains persist across rounds against changing opponents.

## The next build, in order

1. **Detect change without a supplied identity · [Tested](results/spectrum/opponents/report.md).** Across six runs the player committed to the right memory after a median of five games. It averaged 299.8 mates in 312 starts after changes. One pooled table averaged 216.9, resetting on announced changes 264.4 and knowing the name 299.1.
2. **Test retention and recovery · [Tested with limits](binary/OPPONENTS.md).** Before any new practice after reload, White averaged 256.7/312 against A. On the first commitment back to A, all 307 original wins and every move returned in each run. B and C retained every earlier win on clean returns. Under noisy practice four changes were missed and four duplicate memories opened. Keep that test for future improvements.
3. **Repair borrowed rules · [Tested with limits](results/spectrum/repair/report.md).** At the original 42-reset budget the planner reached 42/60, retaining all 38 earlier successes. On the fresh batch the number of goals with every step predicted correctly improved from 31 to 34 at equal observation cost. All six completed replacements were correct, but 17 faulty imports escaped direct rejection. Keep the regression on 67415056, the missed faults and the [CPU comparison](results/spectrum/duel/report.md) as checks.
4. **Demonstrate the two-computer goal · [Tested with limits](results/spectrum/share/report.md).** B sent A 113 bytes between processes. The first study produced zero qualifying combinations. The second produced 20, all recovered by stronger solos that retained tied explanations. In batch 78535002, goal 11, the pair and both improved solos spent 84 credits each. Only the pair among those three had enough readings left to learn the unrelated law in full and reach the goal. Keep the two false transfers and the centralized tie visible. Exclusive success from composition alone remains open.
5. **Connect a second environment · [Tested with limits](binary/BRIDGE.md).** One trained predictor and action selector can control the two-link rig and lamps. Replaying 260 motor commands and 64 presses after switching and restarting reproduced every decision. Pooled practice failed on changed timing. Separate memories helped on unfamiliar timing, with seven fewer swings and 157 fewer lamp goals on familiar patterns versus repeated local practice. Preserve [both scorecards](results/spectrum/bridge/report.md). See the [two-link camera and audio test](results/spectrum/av/report.md) for recovery with missing or misleading observations. The [hidden gravity test](binary/GRAVITY.md) adds online estimation and recall with the camera on. The [component test](binary/IDENTIFY.md) separates the effect of choosing a diagnostic movement from the effect of allowing more corrections. [Listening Lab](binary/LISTEN.md) tests sensor reliability and recall. Keep these benchmarks as we move to the [next proposed demo](#where-we-are).

**Within milestone 5 · [Full chess tested](binary/BOARD.md).** The player learns from full games and self-play. Keep the [human prediction and paired play results](results/spectrum/board/report.md) alongside the earlier [restricted endgame](binary/PRACTICE-CHESS.md) and [opponent recognition](binary/OPPONENTS.md) checks. The [next proposed demo](#where-we-are) builds on these checkpoints.

## Capabilities to train

A world model predicts the consequences of actions. Recognizing a dog, generating an image and completing text need training signals too. The test of integration is whether a skill trained in one setting measurably helps another. Keep a single release someone can run and retain the separate-task baselines. These deliverables span milestones 3–5. All 32-step comparison results stay separate from practice.

| Capability | What we have | What to put in the user's hands |
|---|---|---|
| **See, hear and act** | [Two-link control](binary/LIVING.md) and [sound memory](binary/SENSES.md). The [blackout lab](binary/AV.md) fits two-link motion from videos and commands, then corrects its forecast using stereo. [Gravity Lab](binary/GRAVITY.md) tests whether a learned law can adapt and return to its original calibration. [Diagnostic Lab](binary/IDENTIFY.md) adds feedback for changes in torque, drag and tip mass. [The two-machine lab](binary/BRIDGE.md) shares a predictor of command reliability. | [Listening Lab](binary/LISTEN.md) adapts to changed microphone positions and payloads. Preserve the genuine, speaker and exact-copy cases. Simultaneous hidden motor faults remain open. |
| **Read and write** | [Next-byte prediction](results/074-byte-text/report.md) on project text and a [mixture of context lengths](results/087-adaptive-confidence/report.md). The lab has ten possible captions. | Type a prompt and see completions. Hold out whole documents from several sources, score bits per byte and compare against a trained transformer at equal information and CPU limits. Test whether text instructions change actions correctly. |
| **Recognize and generate images** | [Digit recognition](results/073-byte-digits/report.md) and a learned 48×48 future-frame decoder. | Recognize a dog in a new photo among other classes, including an unknown option. Generate an image from a request and change one attribute while preserving the rest. Measure label accuracy and whether held-out requests are followed. |
| **Learn chess by watching** | [Chess Lab](binary/BOARD.md) fits a full player on move records. Across 17,127 held-out moves, top legal accuracy rose from 34.7% to 35.4% after self-play. [Scores](results/spectrum/board/report.md) include illegal first choices, repeated openings and play with and without search. | Continue practice after restart and test retention. A separate perception test could reconstruct the board from video and compare its decisions to those made from clean move notation. |
| **Play a video game** | Planned. Use a Doom research environment with authorized assets, frames, audio, inputs and objectives. | First predict what a player does and what changes on screen. Then hand over the controls in unseen levels. Compare recordings alone, recordings with buttons and additional practice at a fixed interaction budget. Score task completion and survival. |

### Bits, bytes and the shared model

Keep bytes as a baseline across text, image and sound. [074](results/074-byte-text/report.md) found six useful bytes out of 256 on its text task and got 62.29% of next bytes right at 1.971 bits per byte. [085](results/085-language-scale/report.md) found that forcing a longer match hurt. [087](results/087-adaptive-confidence/report.md) beat either length alone on all 24 new reports by weighting longer matches by training support. A fixed mixture did better on other documents.

A **bit** prediction chooses between two outcomes. A **byte** prediction can choose among 256. Bits per byte measures surprise and does not identify the output format. The [bit pilot](binary/README.md) learned how binary masks move. The board planner packs binary states together for speed. The [byte studies](binary/LAGS.md) predicted a digit label, a text byte or a future cell with separate fits. The lab predicts English bytes from a small alphabet, estimates motion with integer tables and decodes pixels. Neither result settles the best unit for all tasks.

For the next shared predictor, compare bit by bit, one byte at a time and learned groups of bytes on identical streams with the same available history in bytes. Sum coding loss over the original bytes, include encoder cost and measure real decisions, response time and memory. The [earlier shared learner](binary/SHARED.md) trained separate tables. Evaluate a joint checkpoint against separate fits, then remove a modality and check what breaks. Require transfer and retest old abilities before claiming generality.

## Benchmarks to preserve

The [guided planner](results/spectrum/guided.md) solved the original miss, kept the shorter successes and reached 29 of 32 development goals. On fresh measured maps it reached 30 of 32 goals versus 13 for widening under the same CPU and update ceilings. The guided planner simulated 64 paths per packed update. The limits were shared, but the number of individual simulations differed.

**Milestone 5 regressions.** Preserve the 256 held-out chess records and 128 opening blocks for replay. Use new games and players for claims about later versions. Recheck 260 motor commands and 64 lamp presses after a switch and restart. Preserve 128 gravity reversal and return successes, all seven recovered drag failures and the 256 original blackout holds. Keep scores for unfamiliar setups, immediate return and return after visible examples separate.

**Milestone 4 regressions.** Preserve [repair](results/spectrum/repair/report.md), [hidden defenders](results/spectrum/opponents/report.md) and [sharing](results/spectrum/share/report.md). Two altered laws passed the last transfer check despite wrong directions. A better verification policy must detect more faults without spending the reserve that made the two later wins possible.

## What kind of model are we building?

A **causal world model with memory and a planner**. Give it an observation, the actions it can take and a goal. It should learn what changes when it intervenes, simulate alternatives, choose a plan and check what actually happened. When two explanations disagree, it should be able to ask for the observation that would change its decision.

Imagine a machine with unfamiliar buttons and lights. Ask the model to turn on two lights and leave a third off. It should test buttons, work out which effects depend on order, predict the sequence and try it. On another machine it should test which rules still apply. When it returns to the first machine it should remember how that one worked.

We want the same learning and planning machinery to serve different environments, with replaceable skills and compact, inspectable memory. A language interface could translate a request into a goal. The core test is what the model can learn, predict and accomplish. The board planner remains separate. The [two-machine controller](binary/BRIDGE.md) handles a fixed swing trajectory and editable two-press goals. It still needs the clean calibration interface, the command pairing and separate sensor adapters.

## What we should be able to show someone

Give two ordinary computers different experiences. One sends a compact rule. The other finds a conflict with its memory, chooses a test and uses the answer to reach a goal it previously missed. Restart both. They still handle their old tasks. Withdraw the rule and the recipient can explain which conclusions now lack evidence. A third person can replay the decisions, cost and outcome.

## Comparison contract

Specify numerical limits and the transformer configuration **before** scoring. The [earlier transformer comparison](results/126-inquiry/report.md) concerned a different task. The [32-step protocol](results/spectrum/duel/protocol.md) and [three trained checkpoints](results/spectrum/duel/training.json) cover the planner comparison.

| Keep fixed | Report side by side |
|---|---|
| Same unseen worlds, calibration replies, starts, reachable 32-step targets and hidden scoring simulator. Use a separate comparison if the models choose their own questions. | Exact goals, complete paths, wrong forecast cells and abstentions. Score actual executed plans as well as predicted success. |
| Same machine, thread limit, system RAM cap, time budgets and observation allowance. Run inference without a GPU. | Cold start, median and 95th-percentile latency, goals per second, peak process memory, model and retained memory bytes. Separate training time, data and hardware. |
| Same information and tuning access for both sides. Include a simple local baseline, the frozen integer planner and a competitive trained transformer. | Paired results by independent world and across training starts. State which method won at which cost. An advantage on a single task is local evidence. |
| Same recorded inputs for integer and high-precision references. | Audit update, prediction, scoring, search and table construction. Show overflow bounds and any changed decisions. Account for generation, reporting and historical training separately. |

The headline goals are to beat transformers on useful tasks, eliminate floating point from the model and compete using ordinary RAM. We have a CPU result on one shared planner. Broader model comparisons and a complete integer audit remain open. Milestones 1–3 address goals 1–3, 6, 8 and 11. Milestone 4 focuses on goals 4, 5, 7 and 9. Milestones 5–6 test generality and goal 10.

## How we choose work

Keep the active milestone and its next runnable deliverable at the top. Record new ideas here with a test. Discuss changes to the order before replacing an agreed milestone. A failed check belongs with the capability it affects.

Before starting a study, name the user-visible failure it could fix, the capability that would change and the baseline that must survive. Prefer changes that solve a previously missed goal, need fewer observations, preserve an old skill, reduce a real resource cost or expose an unsafe assumption. A small diagnostic is useful when it selects between concrete fixes to such a failure.

The [137](results/137-allocation/report.md) and [138](results/138-value/report.md) allocation results remain available as controls. The proposed next ranking comparison is parked. Resume it if a measured observation bottleneck prevents the integrated model from meeting a milestone.
