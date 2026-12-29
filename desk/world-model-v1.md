# One world model · The first build

**Owner approved the integrated build.** One executable, one training stream, one saved model, one live demonstration. Claude Code owns implementation and Astra is responsible for the mathematics and independent verification. This is a build handoff. Scored runs remain separate. The [earlier architecture](world-model.md) describes the principles. This page chooses the thing to build. [163](163.md) is a diagnostic for the same learner. Its result need not precede the build.

**C35 · Implementation order.** Exercise the common loop first with the double pendulum and drawing. It must be possible to withdraw a motion relation learned on the rig and inspect its effect on a pen decision in the same loaded model. Keep all other adapters in this build. Distinguish operating on public fixtures from working on actual inputs. Report which operations ran, which shifted a prediction, which improved an outcome and how often exact substitution was unavailable. Count rows may carry nearly all natural predictions when sensor errors are unknown and exact contexts do not recur.

**Independent verification.** [These public checks](../binary/v1_audit/README.md) specify the count arithmetic, shared-source withdrawal, restart, joint probabilities and exact finite roles. They are reference results for comparison with the build. The available drawing images have no recorded pen order. The artificial motion-to-mark check verifies a supplied mapping only. Keep claims about real trajectories separate.

## What we should be able to sit down and do

Show it a moving double pendulum. Let the picture go dark while the microphones stay on. Ask it to keep the pendulum upright. Pause before it acts.

1. **Show two futures.** Display what it expects to see and hear after a left pulse and a right pulse. Give each a time and a confidence. Include a no-pulse reference. Keep the unchosen predictions.
2. **Choose and explain.** Show the observable difference that tipped the choice. If the sound fits two motions, it can choose a permitted measurement or say what it still needs to know. Charge time and control cost for looking.
3. **Play the action.** Show the recorded result beside the prediction it committed to. Expose the first wrong prediction. Change the actuator strength without announcing it. Show whether it revises the right relationship, and whether it remembers the previous one when it returns.
4. **Use the same saved model again.** Give it a chess position and ask for a move and the expected reply. Give it a partial animal drawing and ask for the next marks or the name. Give it a first-person navigation recording and ask what would come into view next. Resume the pendulum after saving and reloading. No swapping in a specialist policy.

A person should be able to select any proposed action or mark and see the **prior examples, question, alternatives, forecast and observed result** behind it. The screen can start as a replay viewer. Live speed is a measured goal. A prerecorded control sequence cannot drive the demonstration.

## What makes this one model

Every experience updates the same learned object. For a history, a permissible action or observation request and an elapsed interval, the model predicts a distribution over what can happen next. A decision, a drawing and a description are three uses of that distribution. There is no call to an older controller, drawing engine, classifier, chess evaluator or language model to supply its answer.

**One record.** Store an episode ID, source and sensor identity, local ordering and time interval, availability mask, bytes with shape, requested and applied action, and subsequent joint observation. Store origin and conditions of collection. A missing channel, silence, a masked training target and a predicted sample are distinct. Never add imagined futures back as observations. A statement produced after an action cannot enter the decision which preceded it.

**One checkpoint.** Keep an append-only episode store plus one versioned graph of learned variables, predictive counts, role dictionaries, residuals and dependencies. The checkpoint references immutable episode chunks by their identities and records all versions, source counts and integer sampler state needed for replay. The working state holds alternative histories, current evidence, goal and budget. Loading a task changes the observed fields and legal actions. It never selects another set of learned weights. Source-specific rows are permitted and charged. A program with five disjoint learned tables would still owe us evidence of transfer.

**One operation.** Ask for any subset of future or missing fields given the visible ones. Forecast by reading the distribution. Complete a picture by conditioning and filling fields. Choose by rolling the distribution forward under competing actions. Describe a decision by reading its saved alternatives. Learn by scoring a prediction before observing its answer, then updating the responsible counts. Each result carries its support and the limits of what the observations identify.

## The first implementation

Use the same CPU integer engine for learning, rehearsal, playback and inference. One mixed training job interleaves episodes from all available sources. Save a single reloadable checkpoint. Run the demonstrations and comparisons from it. A failure in one domain stays visible in the common scorecard.

| Input adapter | May provide | Must come from the model |
|---|---|---|
| Pendulum | Timestamped pixels, signed audio samples, commands, actuator limits and measured goal signal | Motion through occlusion, expected sensory effects of a pulse, choice and revision |
| Chess | Position bytes, side to move, legal move menu, observed replies, outcome and aligned words | Resulting board, likely replies, ranked move and contrast with another legal move |
| First-person navigation | Recorded frames, sound, buttons and recorded outcomes | Predicted changes, memory of unseen locations and routes when supported. Require matched branches for a claim about untried actions. |
| Animal photos and drawings | Permitted image bytes, labels when observed, partial sketches, recorded pen paths and page boundaries | Naming from visible marks, next marks, completion and rendering from a requested label |
| Text | Original bytes, utterance boundaries, timing, whether a line is an instruction, observation or subsequent account | Which words identify a goal or observable event, and what continuation fits the motion or move |

Use authorized training material only. Keep the 158 confirmation photos closed. Use a fresh held-out source split before fitting. Preserve whole games, trajectories, drawings, original images and their derivatives together. Record unavailable sources explicitly. A missing adapter means incomplete coverage. No silent substitutions. Environment rules, simulator state used for evaluation, renderers and old expert policies remain external. They cannot answer imagined branches at inference.

### A. Give every observation a route up and back down

Keep original bytes. Start with small addressable fields, including bit planes and local differences, raw sample windows, coordinates relative to a patch, text bytes, actions and elapsed time. Use integer differences and comparisons. Keep timing and source boundaries. The supplied layout tells the learner where a sample was recorded. It does not name objects, joint causes or parts.

Build a coarse-to-fine tree of disjoint child tuples for each emitted packet. Give a tuple a learned predictive role and an index in that role's ordered list. The index and descendants recover the spelling. Reuse dictionary IDs across locations when the same rule works. Overlapping, delayed and cross-channel features are allowed as predictors. Each observed byte is emitted exactly once. Keep a literal escape for a new spelling, with a uniquely decodable route. A lossy preview and an exact reconstruction must be labeled separately.

### B. Fit one normalized law

Serialize an outcome packet in a fixed order, first its joint coarse state, then detail down the tree, including the residuals required to reconstruct the chosen resolution. A packet can include a name and marks, a joint audiovisual event, a board change and subsequent words, or a terminal outcome. Choose the fields to score before opening the target. Keep future fields unavailable when committing a forecast.

For context $c$ consisting of past evidence, action and interval, write the ordered emitted symbols as $u_1,\ldots,u_m$. Use

$$
Q(u\mid c)=\prod_{i=1}^m q_i(u_i\mid c,u_{<i}).
$$

Each factor routes to one learned count row using only available history and earlier emitted symbols. Within a finite valid alphabet start with uniform base mass. For a row with counts $n_v$, total $N$ and a parent distribution $b$ on the same valid alphabet, use

$$
q(v)=\frac{n_v+8b(v)}{N+8}.
$$

A zero-count row inherits the parent and is marked unobserved. Back off by dropping the last learned condition, ending at the shared alphabet row. Restrict and normalize the parent on the valid support before use. Use a canonical escape followed by literal bytes restricted to as yet unnamed tuples. The encoder never gives an already named tuple an escape spelling. Never smooth onto a known illegal action or impossible expansion. The weight eight is an engineering choice. For example, if an equally weighted parent predicts left or right and the child counts are 9 and 3, the forecast is 13/20 versus 7/20. The parent supplies four counts to each side. Store counts exactly. Compare rationals by integer cross-products, draw by integer cumulative mass, and check arithmetic bounds. If fixed-point weights are needed, allocate $2^{24}$ units by largest remainders, break equal remainders by symbol ID, and log lost mass. Rounded distributions cannot authorize equality.

This is a joint distribution by sequential normalization. It gives a concrete consistency test. For a picture, score a name by summing the mass of compatible image expansions at that name. Generate the image by fixing that name and following the same factors. For a partially seen packet, sum the unobserved fields, including any earlier hidden fields. Use exact sums on small tables. Otherwise retain a bounded set of candidate completions, report the unexplored probability bound, and never call a pruned possibility impossible. An observation can condition later guesses. It cannot be entered twice as two independent votes.

**How one event changes the state.** Each alternative has a pointer into the actual episode, a short suffix of recent roles and actions, retained answers to delayed questions, and a reference to a proposed mechanism version. A rollout appends its imagined outcome to a private copy. For a real partial reading $o$, branch each alternative $i$ over compatible completions $u$, weighting the successors by $w_i Q(u\mid c_i)$. Sum weights for identical successor records, normalize and retain their parent links. Update the suffix and delayed questions with the realized event. When all tracked alternatives fail, open a fresh explanation from the original evidence. Track mass lost to pruning separately. Train observed factors once per event. If a required parent is hidden, update only the rows whose inputs are observed, or a separately marked incomplete-data estimate. An inferred completion never becomes a training label.

### C. Discover variables and questions while learning

Start with one shared prediction per compatible output type and retain the separate histories behind it. A repeated error opens a search for a missing distinction. Candidate inputs include raw fields, neighboring and distant fields, delays, ordered actions, products, relative changes and already learned roles. Use the same operations at every level. Compare a more specific row to the current prediction on different episodes. Give a new row a permanent place only if it predicts better after its storage cost. Keep alternatives and the supporting examples so an apparent gain can be reversed.

For the first build use a bounded queue of the 64 largest recent prediction errors per output type, ordered by integer squared probability loss. At each rebuild, try at most 256 candidate tests per selected error. Reserve a quarter for joint or delayed candidates even when all singleton tests fail. Include joint tuples from mismatched episodes, fixed-seed random groups of two to eight fields, and controlled contrasts when legal resets exist. Growing a useful group creates a new field. The local cap limits work at one level. It gives no guarantee of finding an arbitrary hidden interaction.

For **passive recordings**, give the context operator from [160](160.md) and [161](161.md) a specific job. On training episodes make a sparse table $M_{uc}$ linking a spelling $u$ to partial observations $c$ available before prediction. Start with the 70 ways to show four of eight local bits on an eight-bit block. Let $r_u$ and $s_c$ be row and column sums. For an observed row use

$$
W_{uv}=\sum_{c:s_c>0}\frac{M_{uc}M_{vc}}{r_u s_c}.
$$

This means choose a partial observation of $u$, then sample another spelling that fits it. Apply $W$ once to donor outcome distributions to propose a parent prediction for the count row in B. For an unseen spelling query its fixed partial views directly, sending any empty view's share to the ordinary parent. Restrict donors to compatible alphabets, actions and measurement conditions. Fit donors on different originals from the child counts. Let direct backoff and plain overlap averaging compete for the same slot because 161 did not show the special weighting beat simple overlap. $W$ can change an actual prediction even when there are zero exact merges. It cannot certify a substitution.

For **controlled observations**, record the difference in outcome counts after alternative actions from matched starts. Where independently resettable inputs exist, use the [157 signed mixed contrast](157-math.md) on a small number of groups and bisect a group only while the interaction survives. Keep the action, readout, delay and control cost. In the absence of that access, skip this operation. Changing a pixel in a recording does not change the object in the world.

To discover the **question**, subtract the two joint outcome histograms after cross-multiplying by their totals. Keep a small nonempty bucket of distinct outcomes while the signed sum cancels, then try deleting conditions. A resulting conjunction might be “a click now and leftward motion two frames later.” Test that fixed question on independent episodes. A tiny histogram can always suggest a spurious question. Use [157's construction and its sampling warning](157-math.md#3-discover-which-question-to-ask-about-the-future).

Use a proposal partition, an independent selection partition and a locked evaluation partition. Compare codes on the same raw target, with the same parent and fallback. Count actual emitted bits of a deterministic integer range coder plus the dictionary, tests, routes and counts needed to decode. Keep the shortest strict improvement, with a stable byte-order tie break. Freeze a batch of proposals before selection, use each selection episode once per batch of alternatives and retire it. After a winning change, remap its recorded occurrences to the new child tuple or conditional question, rebuild descendants with their own counts and repeat one level up. Keep the unchanged model in the race. A validation gain licenses prediction only. Rebuild from retained records when a dependency changes. Track live online adaptation on separate episodes from frozen testing.

### D. Separate useful prediction from safe substitution

On completely known relations, use [the owner's exact context test](../docs/context.md). Compare each action's joint outputs **and successor roles** by integer cross-products. Start with legal choices, required readouts and termination. Refine backward through the planning horizon. Keep the first distinguishing action sequence. A difference after two moves can force a memory distinction now. Equality for one goal cannot permanently erase a fact needed for another. Counts and earlier spelling indices survive a merge.

Under the explicit measurement law in [163](163.md), carry sets of possible clean answers. A noisy repetition can strengthen or weaken a claim. A missing decisive context blocks a swap. On ordinary photos or recordings the measurement law is unknown. Use reversible predictive sharing there and retain both histories. The model may put most probability on a continuation and still report that exact substitution is unresolved. A failed prediction reopens the affected branch and invalidates dependent plans. A shared source fault changes the joint evidence once.

### E. Act, seek evidence and revise

For board games roll out the observed opponent reply distribution after each legal move. For a physical command roll out the predicted applied action and effects. For a drawing use the likelihood of the observed marks and the requested label. Never maximize over the opponent's reply or a sensor reading as if it were a controllable action.

Keep up to 32 candidate histories. At each decision expand legal actions under the learned law up to eight event intervals, initially limiting work to 4,096 simulated transitions and 32 retained paths per depth. Show one-, four- and eight-step forecasts. Retain the unexpanded mass and explicit unknown outcomes. Use integer expected goal return less measured action and information costs. Compare bounds using the declared worst and best remaining rewards. When the best alternatives overlap, allow a safe probe or return a tentative choice under a stated deadline. Execute just the first action and update.

A candidate question can be a sensor, an ordered sequence or a wait. Prefer probes that separate plausible futures at low cost. For deterministic alternatives of integer weights $w_i$, the mass separated by an answer is $W^2-\sum_b W_b^2$, where $W_b$ is the total weight predicting answer $b$. For noisy predictions compare pairwise total variation of the **answer distributions** using integer cross-products, weighted by $w_iw_j$. Identically noisy alternatives then get zero separation credit. Rank probes within the action budget and allow them only when expected improvement in the subsequent goal decision covers their cost. Use the same conditional model for simulated replies. A passive association cannot justify an intervention on its own.

Commit a trace of forecasts and alternatives before acting. A faithful initial explanation can be a deterministic rendering of these fields. Score learned text separately. If a user changes a goal, rescore the same futures. When a prediction fails, keep the old version, its counterexample and the new prediction. Demonstrate that removing a borrowed relation withdraws its unsupported conclusions without deleting local observations.

## One test of shared knowledge

**Can seeing motion help finish a drawing?** Learn recent displacement, turn and pause patterns on pendulum trajectories. Offer the frozen relation to the pen path learner with a small fixed calibration allowance. Use the same integer coordinate differences and time bins in every comparison. If tracked positions are supplied, label this a trajectory transfer test. Do not count it as discovery from pixels. The predicted next displacement must change the next ink location. Compare free-running contour completions as well as single-step error on unseen drawings.

Hold target data and inference work fixed. Compare with the relation removed, the source transitions shuffled within matched speed bins, target-only learning and constant-turn extrapolation. Log which learned row changed each mark. A common coordinate transform can already encode smoothness. The relations may hurt at sharp corners. A transfer claim requires a held-out improvement over the strongest control and a loss of that improvement when the source relation is removed. A failed transfer stays on the dashboard.

## What earns the name “world model”

The deliverable is a working checkpoint and viewer with the single training and decision loop above. On unseen episodes, record future observation error and coverage by horizon, actual goal outcomes, generation quality and copying checks, which predictions used earlier events, time per decision, persistent and peak bytes, and retention after reloading. Compare with last observation, local counts, action-blind prediction, shuffled temporal memory and the same learner with learned blocks disabled. Measure compaction with exact aliases disabled separately. Byte savings alone cannot establish better decisions.

The minimum demonstration must show a useful action-conditioned forecast, a choice that improves a held-out outcome over the same planner deprived of that forecast, a correction that survives restart, and generation and recognition from one law. Claim learned cross-domain transfer separately. Freeze numerical budgets, data eligibility, controls and success margins before training. Prototype defaults above are choices for one build, open to owner review. CPU and RAM first. The 4090 can later accelerate identical integer counts if checked against the CPU reference. No gradients, floating-point pretraining or external decision model.

## Where the mathematics enters

| Source | Job in this build |
|---|---|
| [Foundational hypothesis](https://github.com/trapperl/quantum-reality-research/blob/main/FOUNDATIONAL_HYPOTHESIS.md) and [integration checkpoint](https://github.com/trapperl/quantum-reality-research/blob/main/INTEGRATION_AFTER_R155.md) | Keep one persistent candidate. Track which action changes which receiver, in which direction and after what delay. Keep a partial order of events. Accessibility here is a measured relation. We infer no physical metric or theory of gravity. |
| [R102, R136, R178 and R185](../docs/quantum.md) | Retain joint evidence, pull delayed questions back into current memory, expose ambiguity, and compare specific interventions. These are classical design choices inspired by the results. |
| [Factor and alphabet discovery](../research/bqp-cancellation-geometry/sudoku/representations.md), [invention](../research/bqp-cancellation-geometry/sudoku/invention.md) and [residual summaries](../research/bqp-cancellation-geometry/residual_summaries_proof.md) | Propose blocks, invent tests when a forecast fails and retain multiplicities and boundary conditions when reusing a future. |
| [Context theorem and spectral characterization](../docs/context.md), [157](../results/157-hidden-groups/report.md), [161](../results/161-structure/report.md) and [162](../results/162-swap/report.md) | Discover questions, estimate distributions separately from proposing groups, and compile only supported substitutions. Exact row tests implement the finite criterion. No eigenvector truncation is assumed safe. |
| [Existing implementation audit](../results/spectrum/repairs.md) and [shared planner prototype](../binary/SPECTRUM.md) | Reuse tested integer arithmetic, replay and planning interfaces after checking their assumptions. Existing scores belong to the individual systems. |

This is a synthesis of the relevant strands of the two projects. It is neither an audit of every derivation nor a claim that all of their assumptions hold together. The deciding evidence will be a working model making and revising its own predictions.
