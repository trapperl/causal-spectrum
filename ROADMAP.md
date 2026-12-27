# Causal Spectrum roadmap

**Build one multimodal predictive world model using Causal Spectrum's mathematics.** From a shared history of images, sounds, symbols and actions, predict how the next observations would differ under alternative actions. Use those predictions to choose a plan, learn from the outcome and preserve earlier skills. The [eleven goals](GOALS.md) still define success.

**Every change to the target model must meet these constraints.** Train from scratch with bits and integers on CPU and ordinary RAM. Use integer operations for input encoding, learning, online updates, memory, prediction, action selection and planning. No floating point, gradients, backpropagation or transformer architecture. Quantizing a previously trained floating-point model does not qualify. Keep external benchmarks, simulators, rendering and reporting clearly separated. Record the arithmetic and overflow bounds before counting a result toward the target.

**The mathematical test.** Apply [contextual equivalence](docs/context.md) to histories. Which distinctions can we drop while preserving predictions under each relevant action? A conflicting continuation is evidence to keep a distinction. For noisy observations, compare conditional outcome counts by cross multiplication. Matching finite samples leave uncertainty about unseen contexts. Keep the evidence needed to split a group if later observations contradict it.

[Run the first integrated model](binary/SPECTRUM.md) · [See the saved demonstration](results/spectrum/demo.json) · [Review prior evidence](binary/ROUTES.md)

## Where we are

**[145 evidence](results/145-hangar/report.md)** · The cart benefited from both sensors and retained useful control on a weaker motor. Hangar estimates improved with history, but the new controller lost 27 net wins on 500 matched skill-2 starts. Preserve the fixed champion. Test reuse on a new goal outside the game before investing in further route optimization.

**[145 · Predict consequences across domains](binary/CONSEQUENCES145.md).** Evaluate one integer prediction method on the effects of interventions in two settings. Check held-out sensory error, control on a cart with an unfamiliar actuator, and return to the original Hangar difficulty. Keep the separate fits explicit. The next proposed test changes the goal while holding the learned dynamics fixed.

**Milestone 5 of 6 · Sight and sound tested together in simulation.** [Watch Chess in the dark](binary/RAIL.md). The trained integer player learned to associate changes it saw with the sounds they produced. Without another image or a move record it reconstructed [eight consecutive turns in 231 of 256 new games](results/spectrum/rail/report.md), versus one when muted. After the camera returned, the original tree recovered 255 sequences. The remaining promotion had two legal explanations with identical observations. The camera uses rendered images and the microphones are simulated. Keep transfer to physical recordings open.

**Comparison results.** [Chess Lab](binary/BOARD.md) is a playable baseline. Its [move predictor](binary/board_fit.js) and [self-play evaluator](binary/board_practice.js) use floating-point gradients. The referee computes the next board. The [pendulum labs](binary/LISTEN.md) also use floating point. Keep their capabilities and scores for comparison, with no learned weights or training targets imported into the integer learner.

**Full-game checkpoint · [Scored twice](results/spectrum/echo/report.md).** After 2,048 self-play games Spectrum scored 364/512 against fixed opponents versus Chess Lab’s 337.5. On 128 additional openings it scored 351 versus 321.5. Direct play was nearly even on the original openings. Spectrum won 75, drew 136 and lost 45 on the new set. It still ranked illegal moves first far more often before the safety filter. Keep the filter in play and track this failure alongside unseen promotions.

**Does contextual equivalence help choose moves?** We kept the learned board effects and compared a [grouped selector](binary/RAIL-CHOICE.md) with the original tree. The tree led on the two match suites, 364 to 348 and 351 to 333. Sharing counts among equivalent contexts helped on one suite and slipped on the other. Keep the original tree as the playing default. The two selectors were close in the blackout test, 231 versus 229.

**Next proposed demonstration · Follow a game after the setup changes.** Turn boundaries and a calibrated array made the current test easier. Moving the microphones dropped exact reconstructions to 33/256. An extra knock per turn dropped them to 43. Use reliable visible turns to recalibrate and learn when to ignore a sound, then retest with the camera off. Give the model a way to identify multiple compatible histories. Preserve the original setup and test continuous, independently recorded audio and video before making real-world claims. Keep the [sensor memory](binary/SENSES.md) and [planner](binary/SPECTRUM.md) in scope.

**What counts as multimodal progress.** Show that experience in one stream improves a prediction or decision in another on held-out sessions. Compare with separate fits and repeat with a missing or shuffled stream. Report which information is redundant. A text rendering of a move and its board update alone cannot establish transfer to independent sensory inputs. Test the same mechanism with image and sound observations, including blackouts and fake knocks. Keep [independent discovery](#build-order) as milestone 6.

The other [planned capabilities](#capabilities-to-train) remain in scope, including language, image understanding and generation, and playing a video game. Return to pendulum development when a shared change needs a test of retained skills or addresses a concrete failure that matters in another environment.

## Working demonstrations and comparison baselines

**Try [Chess in the dark](binary/RAIL.md).** Run `python binary/rail_build.py Chess-in-the-Dark.html`. On the sixth hidden turn a knight landing on b7 changes the explanation of a pawn move two turns earlier. Compare the same excerpt with two microphones, muted audio or an extra knock.

**Try [Spectrum Chess](binary/ECHO.md).** Run `python binary/echo_build.py Spectrum-Chess.html` and open the file. Click **Prediction** to watch four squares change when Black castles. Reveal the human move or take over the game. [Chess Lab](binary/BOARD.md) remains available for comparison.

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
| **5 · A second useful environment** · **Current priority** | Feed in a different stream of states, actions and outcomes through the same interface. Set a goal without editing the planner. | Use the same integer checkpoint to predict action consequences across modalities. Preserve the [pendulum](binary/BODY.md) and [button-and-lamp system](binary/WORLD.md) comparisons. Test a recorded workflow and the [capabilities below](#capabilities-to-train). Keep earlier tasks passing and measure decisions improved on unseen sessions. |
| **6 · Independent discovery** | Learn a predictive distinction from observations without a hand-written detector for it. Propose a simpler rule or computation, look for a counterexample and share it if it survives. | Compare the candidate with a trusted calculation. Save assumptions, failures, exact work saved and a recipient's independent replay. Distinguish learned discoveries from algorithms supplied in code. |

**What self-play showed.** On the [rook endgame](binary/PRACTICE-CHESS.md), White improved from 90 to 143 mates after 512 practice episodes but fell to 136 after 4,096. On [full chess](results/spectrum/board/report.md), the practiced player won 89, drew 93 and lost 74 against its imitation predecessor without search. Most of the overall point gain came against a separate capture heuristic. The next question is whether gains persist across rounds against changing opponents.

## The next build, in order

1. **Detect change without a supplied identity · [Tested](results/spectrum/opponents/report.md).** Across six runs the player committed to the right memory after a median of five games. It averaged 299.8 mates in 312 starts after changes. One pooled table averaged 216.9, resetting on announced changes 264.4 and knowing the name 299.1.
2. **Test retention and recovery · [Tested with limits](binary/OPPONENTS.md).** Before any new practice after reload, White averaged 256.7/312 against A. On the first commitment back to A, all 307 original wins and every move returned in each run. B and C retained every earlier win on clean returns. Under noisy practice four changes were missed and four duplicate memories opened. Keep that test for future improvements.
3. **Repair borrowed rules · [Tested with limits](results/spectrum/repair/report.md).** At the original 42-reset budget the planner reached 42/60, retaining all 38 earlier successes. On the fresh batch the number of goals with every step predicted correctly improved from 31 to 34 at equal observation cost. All six completed replacements were correct, but 17 faulty imports escaped direct rejection. Keep the regression on 67415056, the missed faults and the [CPU comparison](results/spectrum/duel/report.md) as checks.
4. **Demonstrate the two-computer goal · [Tested with limits](results/spectrum/share/report.md).** B sent A 113 bytes between processes. The first study produced zero qualifying combinations. The second produced 20, all recovered by stronger solos that retained tied explanations. In batch 78535002, goal 11, the pair and both improved solos spent 84 credits each. Only the pair among those three had enough readings left to learn the unrelated law in full and reach the goal. Keep the two false transfers and the centralized tie visible. Exclusive success from composition alone remains open.
5. **Connect a second environment · [Tested with limits](binary/BRIDGE.md).** One trained predictor and action selector can control the two-link rig and lamps. Replaying 260 motor commands and 64 presses after switching and restarting reproduced every decision. Pooled practice failed on changed timing. Separate memories helped on unfamiliar timing, with seven fewer swings and 157 fewer lamp goals on familiar patterns versus repeated local practice. Preserve [both scorecards](results/spectrum/bridge/report.md). See the [two-link camera and audio test](results/spectrum/av/report.md) for recovery with missing or misleading observations. The [hidden gravity test](binary/GRAVITY.md) adds online estimation and recall with the camera on. The [component test](binary/IDENTIFY.md) separates the effect of choosing a diagnostic movement from the effect of allowing more corrections. [Listening Lab](binary/LISTEN.md) tests sensor reliability and recall. Keep these benchmarks as we move to the [next proposed demo](#where-we-are).

**Within milestone 5 · [Integer chess](binary/ECHO.md) tested with limits.** The model ranks moves using learned board consequences. Save the [original and follow-up results](results/spectrum/echo/report.md), [floating-point comparison](binary/BOARD.md), [restricted endgame](binary/PRACTICE-CHESS.md) and [opponent recognition](binary/OPPONENTS.md) checks. Both full chess players receive geometric menus. Repeated rounds of practice and learned legality remain open.

## Capabilities to train

A world model predicts the consequences of actions. Recognizing a dog, generating an image and completing text need training signals too. The test of integration is whether a skill trained in one setting measurably helps another. Keep a single release someone can run and retain the separate-task baselines. These deliverables span milestones 3–5. All 32-step comparison results stay separate from practice.

| Capability | What we have | What to put in the user's hands |
|---|---|---|
| **See, hear and act** | [Two-link control](binary/LIVING.md) and [sound memory](binary/SENSES.md). The [blackout lab](binary/AV.md) fits two-link motion from videos and commands, then corrects its forecast using stereo. [Gravity Lab](binary/GRAVITY.md) tests whether a learned law can adapt and return to its original calibration. [Diagnostic Lab](binary/IDENTIFY.md) adds feedback for changes in torque, drag and tip mass. [The two-machine lab](binary/BRIDGE.md) shares a predictor of command reliability. | [Listening Lab](binary/LISTEN.md) adapts to changed microphone positions and payloads. Preserve the genuine, speaker and exact-copy cases. Simultaneous hidden motor faults remain open. |
| **Read and write** | [Next-byte prediction](results/074-byte-text/report.md) on project text and a [mixture of context lengths](results/087-adaptive-confidence/report.md). The lab has ten possible captions. | Type a prompt and see completions. Hold out whole documents from several sources, score bits per byte and compare against a trained transformer at equal information and CPU limits. Test whether text instructions change actions correctly. |
| **Recognize and generate images** | [Digit recognition](results/073-byte-digits/report.md) and a learned 48×48 future-frame decoder. | Recognize a dog in a new photo among other classes, including an unknown option. Generate an image from a request and change one attribute while preserving the rest. Measure label accuracy and whether held-out requests are followed. |
| **Learn chess by watching** | [Spectrum Chess](binary/ECHO.md) learned from 3,052 games with integer arithmetic. [Chess in the dark](binary/RAIL.md) followed 146 complete games without a single move error, versus 53 with vision alone, under intermittent simulated hand obstruction. | Learn timing and recover after sensor changes. Preserve clean play after reloading. Check new physical recordings and handle promotion ambiguity. |
| **Play a video game** | [145 · Hangar](binary/doom/HANGAR145.md) uses the 538-decision champion on a harder setting. Test the value of a learned landmark graph and a second correction. [144](results/144-hangar/report.md) remains a skill-1 baseline. Keep E1M2 unseen. | First predict what a player does and what changes on screen. Then hand over the controls in unseen levels. Compare recordings alone, recordings with buttons and additional practice at a fixed interaction budget. Score task completion and survival. |

### Bits, bytes and the shared model

Keep bytes as a baseline across text, image and sound. [074](results/074-byte-text/report.md) found six useful bytes out of 256 on its text task and got 62.29% of next bytes right at 1.971 bits per byte. [085](results/085-language-scale/report.md) found that forcing a longer match hurt. [087](results/087-adaptive-confidence/report.md) beat either length alone on all 24 new reports by weighting longer matches by training support. A fixed mixture did better on other documents.

A **bit** prediction chooses between two outcomes. A **byte** prediction can choose among 256. Bits per byte measures surprise and does not identify the output format. The [bit pilot](binary/README.md) learned how binary masks move. The board planner packs binary states together for speed. The [byte studies](binary/LAGS.md) predicted a digit label, a text byte or a future cell with separate fits. The lab predicts English bytes from a small alphabet, estimates motion with integer tables and decodes pixels. Neither result settles the best unit for all tasks.

For the next shared predictor, compare bit by bit, one byte at a time and learned groups of bytes on identical streams with the same available history in bytes. Sum coding loss over the original bytes, include encoder cost and measure real decisions, response time and memory. The [earlier shared learner](binary/SHARED.md) trained separate tables. Evaluate a joint checkpoint against separate fits, then remove a modality and check what breaks. Require transfer and retest old abilities before claiming generality.

## Benchmarks to preserve

The [guided planner](results/spectrum/guided.md) solved the original miss, kept the shorter successes and reached 29 of 32 development goals. On fresh measured maps it reached 30 of 32 goals versus 13 for widening under the same CPU and update ceilings. The guided planner simulated 64 paths per packed update. The limits were shared, but the number of individual simulations differed.

**Milestone 5 regressions.** Preserve both batches of 256 held-out chess records and 128 opening blocks, plus the 256 audiovisual games and the indistinguishable promotion pair. Use new games and players for claims about later versions. Recheck 260 motor commands and 64 lamp presses after a switch and restart. Preserve 128 gravity reversal and return successes, all seven recovered drag failures and the 256 original blackout holds. Keep scores for unfamiliar setups, immediate return and return after visible examples separate.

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

The target model must use integer arithmetic throughout. Compare it with transformers on useful tasks using ordinary RAM. We have a CPU result on one shared planner. Broader model comparisons and a complete integer audit remain open. Milestones 1–3 address goals 1–3, 6, 8 and 11. Milestone 4 focuses on goals 4, 5, 7 and 9. Milestones 5–6 test generality and goal 10.

## How we choose work

Keep the active milestone and its next runnable deliverable at the top. Record new ideas here with a test. Discuss changes to the order before replacing an agreed milestone. A failed check belongs with the capability it affects.

Before starting a study, name the user-visible failure it could fix, the capability that would change and the baseline that must survive. Prefer changes that solve a previously missed goal, need fewer observations, preserve an old skill, reduce a real resource cost or expose an unsafe assumption. A small diagnostic is useful when it selects between concrete fixes to such a failure.

The [137](results/137-allocation/report.md) and [138](results/138-value/report.md) allocation results remain available as controls. The proposed next ranking comparison is parked. Resume it if a measured observation bottleneck prevents the integrated model from meeting a milestone.
