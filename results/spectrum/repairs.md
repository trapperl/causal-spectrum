# Where the mathematics changed the result

**These are separate replacement studies.** The new learners share [integer response tables](../../binary/effect_rows.py). They do not yet share one trained memory across all tasks. The [original results](../../RESULTS-AUDIT.md) keep their original methods and scores. [Proposed architecture](../../desk/world-model.md) · [Mathematical reading](../../desk/math-astra.md) · [Independent review](../../desk/claude.md#answers)

## What counts as evidence?

1. For a fixed question, compare the full row of answers for every required action. Integer counts can be reduced by their common divisor for exact comparison. Retain the measured counts. Missing evidence cannot certify equality.
2. Test what is lost when a class is replaced by one representative. Identical answers on the measured table establish a storage result. Test new predictions, actions and task performance separately.
3. Test the learner with sharing disabled, or with classes scrambled under matched conditions. Report where the evaluation changed, including failures. Equal empirical proportions from a few examples can occur by chance. Matched interventions and passive recordings support different claims.

## Control and perception

| Study | Where the mathematics entered | What the comparisons show |
|---|---|---|
| [Single pendulum](repair-body/report.md) | Pixel questions selected by disagreement. Compatible motor rows predicted a missing response only on unanimity. | All 8,020 inferred responses matched a later check on a structured simulator grid. Both old and new stereo controllers held 64/64 by four seconds. The new one held 22/64 muted during the gap and 64/64 muted with continuous vision. Training differed. |
| [Double pendulum, direct action measurements](direct-links/report.md) | Separate passive movement from the measured response to each command. Share only identical response rows. Check a cheaper acquisition rule separately. | 256/256 through 400 ms on each of two panels. At 600 ms, 153 on the original panel versus the preceding 164. The controller used integer scores and no derivative estimates. Planning allowed hypothetical values outside the actuator range. |
| [Double pendulum, earlier integer version](repair-links/report.md) | Measured acoustic contrasts, separating questions and matching response rows. | 256/256 holds during a 400 ms visual gap with stereo, zero muted. Replacing grouped sound questions with representatives changed zero live commands. All 129 motion rows differed. At 600 ms it held 164 against the earlier 168. |
| [Changed microphones](../../binary/LINK-LISTEN.md) | Equivalent acoustic questions contributed to the same vote. | 182/192 paired events passed against 179 using one representative. An identical acoustic copy remained ambiguous. This measures sensing. |
| [Hidden mechanism changes](repair-links/report.md) | A new probe chosen by its smallest predicted separation between candidate responses. | On follow-up schedules the cheapest separating pulse passed 0/128 strict gravity trials and 0/192 other trials. The margin pulse passed 120 and 176. Both kept balance on every trial. The rule was chosen after seeing earlier failures. The payload scorer was corrected and rerun. |
| [Rigs and lamps](../../binary/LINK-TRANSFER.md) | Compare ordered histories across two machines with a supplied correspondence. | Shared experience reached 7,589/8,192 lamp puzzles and 5/256 rigs, against 6,324 and zero with own sessions. Sharing additional support by class cost six puzzles and added no rigs. |
| [Four switches](repair-switch/report.md) | Matched interventions selected pixels. Equality across actions compressed 1,296 histories to 16 classes. | Measured answers were preserved. All five seeds answered 8,192/8,192 on a brightness-sign task, a different target from the earlier JEPA task. |

**Instrumentation matters.** Both pendulum systems receive simulated video, audio and a history of their own commands. Neither receives independent confirmation of delivered torque. The earlier double-link experiment used 13,371,648 simulated swing-search transitions plus calibration. Its integer control path includes finite-difference slope estimates and a supplied quadratic backup. It uses no neural backpropagation. The newer balance controller replaces those estimates with directly measured responses. The original simulator, instrument and evaluation still use floating point.

## Decisions, language and pictures

| Study | Where the mathematics entered | What the comparisons show |
|---|---|---|
| [154 · Stockfish chess](../../binary/CHESS-REPAIR.md) | Exact conditional movement rows, refinement by successors and self-play selection of how much detail to retain. | [Rated score](../154-chess-repair/report.md) 49.6% versus 12.0% with separate addresses, 5.9% shuffled and 58.7% for the replayed original. The selected player kept 184 mirror pairs. Zero positional merges beyond reflection. |
| [Chess](../../binary/CHESS-SPECTRUM.md) and [support control](repair-chess/support.md) | Reuse evidence between moves with equal measured response proportions. | 1,206 choices changed on 4,515 positions. Human matches fell from 1,217 to 1,188, then to 1,171 and 1,161 at support floors two and four. No playing-strength measurement. |
| [Language](../../binary/WORDS-SPECTRUM.md) | A phrase class can restrict legal moves before choice. Forecasts can be checked against archived continuations. | A taught paraphrase changed 600/1,187 choices. Literal lookup lacked that wording by design. Shared forecasts got 114 exact reply categories in 597 attempts against 74 in 451. No evidence of general language or access to private reasoning. |
| [Letters and sketches](../../binary/PICTURE-SPECTRUM.md) and [controls](../../binary/PICTURE-CHECKS.md) | Search for dependent blocks, then group local spellings by measured contexts. | The original vote read 19/26, shuffled blocks read 21. Requiring two observations reduced 15 local merges to one. No held-out reading decision in the follow-up relied on substitution. Nine substitutions occurred in six of 54 drawings. No demonstrated quality gain. |
| [79-piece drawing repair](../153-drawing-repair/report.md) and [review](../../binary/INK-REPAIR.md) | Used the original learned joins, covered whole pieces, refined conflicts and generated under joint constraints. | Ink F1 reached 60.9% on development drawings, 60.2% without role questions, 13.6% scrambled. Of 100 attempts, 95 completed. Recognition remains unmeasured. |
| [Image archives](../../binary/PICTURE-NATIVE.md) | Integer memory and controls for new drawing, recognition, copying and restoration tests. | In a small integration check all six slow outputs copied training glyphs. No full archive, photo or new human evaluation here. The old picture series 146–152 has not been independently reproduced with this learner. |
| [Hangar route](../../binary/doom/SPECTRUM-REPAIR.md) and [free navigation](../../binary/doom/SPECTRUM-NAVIGATION.md) | One policy calibrates a correction to a supplied route. A separate policy selects every move using observations and past buttons. | The route search and stall detection now use integer decisions. No native run using the owner's recording or game data here. The old champion’s score cannot be carried over. |

## Still open

One learned memory spanning all skills, autonomous invention of new variables after contradictions, safe substitution across untested futures, a native Hangar result, a new Stockfish match and a blind evaluation of drawings are open. The tests above give individual rules specific jobs. They cannot establish all of these claims together.
