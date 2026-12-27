# One world model that learns which differences matter

**Architecture for owner review. No implementation or training is authorized.** [Astra’s reading](math-astra.md) · [Claude’s reading and objections](math-claude.md) · [Project goals](../GOALS.md) · [What the previous systems measured](../README.md#which-mathematics-produced-which-result)

The question the model must answer is **“Given this history, what would change if I did one thing instead of another, and what evidence could prove me wrong?”** The same learned relationships must support listening, looking, remembering, drawing, choosing an action and explaining the choice. The old drawing, Stockfish and Hangar systems remain comparisons. None supplies a decision to this design.

## The decision the two readings left open

Claude starts observations together and splits on a conflict. Astra keeps histories separate until the evidence justifies substitution. I propose doing both at different levels. **Keep the evidence separate. Start with a simple shared explanation. Make that explanation earn the right to predict, and give it no power to erase evidence.** This is Astra’s proposed resolution, pending the owner’s decision.

The learner may predict several histories with one tentative law. A counterexample splits its predictions. Only an exact check can authorize lossless sharing of a table. If no such sharing occurs, report zero. The permanent memory must answer all declared questions. A planner may temporarily ignore detail for one goal if it records the restriction. Changing the goal reopens the full memory.

## What goes in and what stays

**One event record.** Keep source, local time, ordering or overlap, raw bytes, shape, missing channels, action requested, action actually applied when known, resulting observations and provenance. A camera contributes pixel bytes with spatial layout. Audio contributes signed samples with channel and timing. Touch, controls, text and other sensors keep their own boundaries. An absent sound channel differs from a measured silence. Neither a global frame rate nor a flattened string should destroy that evidence.

**One store with three linked views.**

| View | What it holds | When it changes |
|---|---|---|
| Evidence | Specific episodes, measured joint outcomes, interventions, demonstrations, source links and counterexamples | On every observation. A prediction never becomes a measurement. |
| Predictive structure | Discovered blocks, relations, alternative laws, support, distinguishing questions and reversible classes | When observations contradict a law, confirm a prediction, or expose a missing variable |
| Working state and plans | Possible current histories, fast changes, persistent relationships, candidate continuations and expected consequences | With each event, action, goal change or revision of a dependency |

A single learned relation has one identity across domains. Encoders may describe measurement format and legal controls. They may not supply ears, chess tactics, room identities, routes, or which modalities belong together. Supplied rules and labels are declared inputs. A real-time input cannot see future frames, map coordinates withheld from the player, test labels, or the expert's next action.

## How the mathematics changes the model

### 1. Discover the variables

[Independent factors and hidden alphabets](../research/bqp-cancellation-geometry/sudoku/representations.md) address what to learn about. On twelve constructed networks, using the original columns decided 2. Grouping columns while keeping every pattern decided all 12. Equivalence preserved all 12 and reduced the rows from 4,755 to 2,000. **Discovery changed what could be solved. Equivalence changed how much had to be kept.** That separation determines the controls below.

For a complete finite relation, a split into independent factors must reproduce the whole relation from their permitted combinations. For a camera stream, enumerating a whole scene is infeasible. Start with measured events and propose small collections across locations, sensors and delays. Include disconnected and three-way candidates even where every pair appears independent. Prefer candidates that explain a recorded error on separate episodes, subject to a stated memory and search budget. A missing combination remains unknown unless it is excluded by evidence or a declared rule.

[Equation invention](../research/bqp-cancellation-geometry/sudoku/invention.md) provides the next move when the variables fail. In its finite example, a parity law accepts 111 along with 001, 010 and 100. A product of the first two bits separates the false case. In the proposed learner a failure likewise triggers a search over conjunctions, relative positions, order and delay. Keep a new variable only with its distinguishing example, its scope and its cost. Candidate operations are supplied. Which one works must be learned. This limited search has no guarantee of finding a useful block in noisy video.

### 2. Learn effects and test which observations matter

For each history, record the distribution of **joint** results after each possible action, preserving timing, measurement availability and source. Compare actions on matched starting conditions whenever interventions are possible. Keep passive associations separate. A player's recording of one route tells us what happened along that route. It cannot establish the outcome of the buttons never tried.

A proposed classical measure of the effect on a chosen receiver is the total variation between measured outcome rows. For counts $n_y,m_y$ with positive totals $N,M$, it is

$$
D=\frac{\sum_y |n_y M-m_y N|}{2NM}.
$$

Store numerator and denominator. Keep the full signed differences as well. Two actions can have the same magnitude and opposite consequences. Retain the receiver, intervention, background and delay on every comparison. A common failure can make several sensors vote together. Test joint readouts and shared sources before giving a second sensor extra weight. [Causal questions R34, R95 and R135–139](../docs/quantum-index.md) · [Directional limits R185](../docs/quantum.md#r185) · [Shared failure study](../binary/SOURCES.md)

### 3. Keep the past that a future action can expose

[The hidden switch](../binary/DISCOVERY.md#a-hidden-switch) gives a concrete example. Histories C and CBB each gave 10 ones in 11 noisy readings. After A the readings were 0 of 11 and 8 of 11. The new variable was a memory of which path led here. The distinguishing question was “what happens after A?” These are samples. A noisy mismatch can justify investigation without proving the underlying laws differ.

Use a fast estimate for recent motion, sound transients and immediate action effects. Retain slower relations when they predict across gaps, changes of viewpoint or interventions. Test several event lengths and elapsed times. The slow view must justify its cost by improving a later forecast when the recent evidence is held fixed. Keep separate rates for different sources. A shared slow signal alone does not prove a common clock. [R102 and R136](../docs/quantum.md) motivate preserving joint information and working backward from future observations. [R149, R165–166 and R172](../docs/quantum-index.md) motivate testing persistence, timing and higher-order signals separately. These are proposed classical uses of results from other settings.

A mental map here is a set of possible places and the actions, delays and observations connecting them. A closed door seen before and after pressing a switch may look identical. If trying the handle later has different consequences, the switch event survives. Keep multiple candidate locations when the view is ambiguous. If the expected next landmark fails, lower confidence, revisit the link, and consider a different probe. Route confidence must never disable evidence of stalling.

### 4. Check what can safely share a representation

Use the [finite substitution theorem](../docs/context.md) directly for a completely specified block and its context family. Two spellings can share a name exactly when substituting either preserves acceptance in every context. The spectral result identifies the same classes when all positive modes except the single global constant are retained under its assumptions. Do not claim that dropping small modes preserves every distinction. Use exact rows for the integer decision. This uses the equivalence result without running a floating-point eigensolver.

For a bounded controlled process, start with current readouts, available actions and terminal conditions. For each action compare distributions over **both the next joint observation and the next state class**. With positive row totals, equal probabilities require

$$
n_{h,a}(y,k)\,N_{g,a}=n_{g,a}(y,k)\,N_{h,a}
$$

for every observation $y$, class $k$ and admissible action $a$. Refine classes backward through the declared horizon. A mismatch saves the action sequence and readout that separated the histories. For a complete finite model, equal current answers and equal rows over equivalent continuations suffice to preserve the declared future tests by induction. This is a proposed sufficient construction. It does not establish a minimal representation of a real noisy world.

| Status | Permitted use |
|---|---|
| Exact within a complete declared relation | Substitute for the tested questions and horizon. Retain a way to recover evidence and counts. |
| Same measured proportions | Share storage for identical recorded distributions with separate sample totals, support and provenance. Do not infer equality on untried actions. |
| Tentative match, sparse or noisy | Try a prediction with uncertainty or seek a distinguishing observation. Keep separate source histories. Similarity is not transitive. |
| Conflict | Split or retain competing explanations, invalidate dependent plans and record why. If evidence needed to recover a split was lost, downgrade the claim. |

A planner may reuse a remaining path only when it preserves the remaining questions, joint feasibility and boundary conditions. Keep weights when counting alternative paths. Local pairwise agreement alone can admit globally impossible combinations. [Residual summaries](../research/bqp-cancellation-geometry/residual_summaries_proof.md) · [Future readouts](../research/bqp-cancellation-geometry/late_readout_proof.md) · [Path laws](../research/bqp-cancellation-geometry/sudoku/path_laws.md) · [Global constraints](../research/bqp-cancellation-geometry/sudoku/global_pairs.md)

### 5. Choose an action, expose an error and revise the model

Forecast short action sequences under the remaining explanations. Compare predicted goal outcomes, explicit failure costs and resource use using integer fractions. Preserve uncertainty when actions disagree. A safe probe that separates explanations can be more useful than guessing. For $n$ equally weighted deterministic candidates predicting answers in groups of size $n_i$, the ordered pairs separated are $n^2-\sum_i n_i^2$. [The integer planner](../binary/SPECTRUM.md) used this idea in a specialized setting. With noisy replies use predicted distributions and repeated probes, and report the separate assumptions. Test action order since a reversed probe may fail. [Ordered probes](../binary/PROBES.md)

When evidence cannot separate two answers, [R178](../docs/quantum.md#r178) explains a limit. If the available input is identical and the true targets are distance $D$ apart, one fixed prediction must miss at least one by $D/2$ in a metric. Distinguish “not tried”, “known by deduction”, “observed” and “indistinguishable under these allowed tests”. The last needs an argument about all allowed tests.

Record the prediction **before** acting. Compare the next observation to it. Store the surprise, the question that failed and any resulting revision. Commentary should report that record, including a rejected alternative and what would reverse the choice. Test the account against the decision log. Only claim that language affects planning if changing an instruction before the decision changes the predicted choice for the right reason.

## What the same memory would do

| Situation | What the model would have to learn | Test that could expose a shortcut |
|---|---|---|
| Read or draw an animal | Find groups of strokes and space that constrain other regions. Reading asks which labels are compatible with the observed parts. Drawing fixes a label, proposes the most constrained missing part, checks whole-picture compatibility, and backtracks on conflict. Preserve multiple legal completions. | Hold out artists and an animal. Compare with local counts, equal-size random groups, nearest sketches and shuffled part locations. Report all drafts, including failures. No new owner ratings required for the first tests. |
| Hear a knock while sight is absent | Predict which measured sounds precede motion, where the effect occurs, how long it lasts and whether the context makes the sound unreliable. | Omit hand-selected frequencies and strike labels. Swap channels, insert decoys, change the mechanism, and withhold the camera. An acoustically identical decoy may be undecidable until another observation arrives. |
| Navigate | Infer different places behind identical views using action consequences. Retain uncertainty when a route fails. | Start off the demonstration, change the route and compare with blind playback, best fixed edit, muted audio and shuffled history. Separate map prediction from finishing the level. |
| Track and play chess | Infer move consequences, track hidden changes and compare future boards toward a stated goal. Keep a legal move provider, if used, outside the learned claims. | Score predicted board changes separately from play. Compare the same search with learned, shuffled and supplied transitions. A separate hand-built evaluator cannot be credited to the learner. |
| Learn across domains | Reuse a measured relationship after checking the mapping between observations and actions. For example, two cues may jointly reveal a change that either cue alone hides. | Train on one source, then freeze its learned relation and limit target examples. Remove just that relation, shuffle the source links and compare with a target-only model. Show the prediction that depended on the source. Disclose any supplied mapping. |

**Example of a drawing decision, invented for explanation.** Suppose a loop and a point both fit above a face. A tally might treat them as substitutes. Cover the lower half of the picture, then reveal a continuation that accepts a loop but rejects the point. That continuation separates the roles. A later request to draw the covered picture must respect the split. The model should be able to point to the separating example. Only a complete rule can establish rejection from a missing combination. A collection of sketches generally supplies positive examples alone. In that setting a missing combination stays uncertain. This is the unsolved part of applying the finite proof to art.

## What would have to pass before making a claim

These are proposed tests in order. There is no job request attached.

1. **Recovery on a known small world.** Hide the generating variables from the learner. Include a joint-only cue, delayed readout, ambiguous pair requiring actions in order, a common sensor fault, a pair genuinely indistinguishable under all permitted probes, and a goal change. Require every certified replacement to preserve every enumerated test. One counterexample defeats that certificate.
2. **Identify which operation changed the answer.** Hold evidence, runtime budget, actions and evaluator fixed. Compare raw variables, discovered blocks without merging, blocks with exact sharing, shuffled groups of matched size and removal of each proposed source of evidence. Exact lossless sharing must preserve forecasts. Report bytes saved separately. Only representation discovery, improved estimation, intervention selection or additional search within a fixed budget may earn separate performance credit.
3. **Require actual transfer.** Use unseen sources, tasks and combinations. Repeat with the learned source relation removed and with correspondence shuffled. Predeclare the test set, paired decision rule, minimum useful effect, costs and stopping conditions before training. If the advantage survives shuffling, the evidence does not support the claimed transfer. Check retention on old tasks after every new one.
4. **Only then test scale.** Try recorded multimodal streams and drawing with existing authorized data first. Count invalid or unsupported predictions, abstentions, effect errors, goals achieved, peak memory, bytes per example and CPU time. Use the same input and resource budget for external benchmarks. Stop if the required memory or noise handling is unworkable.

**Arithmetic boundary.** Integer-only from learning inputs through proposals, sampling, grouping, updates and action selection. Use exact fractions or disclosed integer fixed point, with checked capacity for products and totals. Overflow invalidates a comparison. No gradient updates, neural backpropagation, floating-point feature pretraining or hidden external planner. Separately disclose simulator, renderer, reporting and comparison-system arithmetic. The learned state must support source removal, revision and replay.

**Reporting boundary.** Every result must say which mathematical operation actually ran, what humans supplied, how many states or decisions changed, which held-out outcome changed relative to the matched control, what failed, and what remains unknown. A pipeline that calls a rule with zero effect must report zero effect.

## Review scope

The public [research index](../RESEARCH_INDEX.md), [study register](../docs/quantum-index.md), proof notes, mechanism studies and experiment reports inform this proposal. The reviews cover the mathematical families and selected derivations in depth. They are not independent replications or a proof audit of every source. Exact finite mathematics, observed engineering results and suggested translations to a noisy world have different status. The main open questions are discovery of useful large blocks, finite-sample uncertainty, affordable reversible memory and genuine cross-domain transfer.
