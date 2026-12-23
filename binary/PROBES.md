# Which experiment would tell the explanations apart?

The binary model learned the effects of individual actions. It then chose experiments by asking where the surviving explanations would predict different readings. **In 835 cases, no single action could help, but a two-action experiment could.** The model found one for every such case. It made 1,656 correct diagnoses across the 1,670 paired trials. Random sequences of the same length gave 1,004 correct diagnoses.

We also gave it cases where the explanations agree after **every possible action sequence**. It left those cases unresolved. That guarantee depends on including the right explanations in the first place.

[Full counts](probe-results/probe.json) · [Learned action tables](probe-results/operators.json) · [Reference failure](probe-results/stress.json) · [Reproduce](#reproduce)

## One experiment the model designed

In world 11, opening row 255, the apparent state is 000. Either the state really changed to 000 or it stayed at 111 and every output bit was inverted. The three bits stand for visual lane, tone and tap parity. The model can repeatedly query the same binary sensor, number 5. We give the actions English names here. The learner saw numbered operators.

| Action sequence | Predicted bit if the world changed | Predicted bit if outputs flipped |
|---|---:|---:|
| Read again | 1 | 1 |
| Toggle audio | 1 | 1 |
| Invert all three bits | 0 | 0 |
| Rotate bits right | 1 | 1 |
| Rotate right, then toggle audio | 1 | 1 |
| **Toggle audio, then rotate right** | **1** | **0** |

The selected experiment moved the audio bit into the position the sensor needed to see. The world-change simulation returned 11110. The output-fault simulation returned 00001. The model identified both causes. The other rows show counterfactual predictions, with no extra readings supplied to the planner.

Of the 835 two-action experiments, 128 repeated an action and 707 used two different actions. In all 707, reversing the order erased the distinction. The [order check](probe_stress.py) replayed both orders using the simulator's physical states.

## How the experiment works

The [previous experiment](CHANGE.md) produced 8,760 real switches with a stationary counterpart that gave exactly the same sensor log. We [reconstructed](probe_cases.py) those logs and checked equality before intervention. We retained the earlier model's top current-state estimate even in its 182 abstentions. That estimate was wrong in 40 of 8,760 cases. The observer had no access to the true physical state.

Each case has three randomly available actions drawn from nine reversible ones. They can toggle one bit, swap two positions, flip all bits or rotate the positions. The reference condition adds one random control that physically sets one bit to zero. Every experiment starts from a resettable copy of the post-log system. After the selected actions, the model reads the same sensor that provided the first report at the final timestamp. It receives five noisy bits, each with an independent 10% chance of error. A majority eliminates explanations that predicted the other value. A further experiment, if needed, starts from the same original state.

We supplied three possible causes, in different combinations.

- **World change** means the physical state flipped and sensing works as calibrated.
- **Output reversal** means the physical state stayed fixed and each sensor inverts its final answer.
- **Input reversal** means the physical state stayed fixed and sensing complements all three input bits before computing the answer.

The original logs use sensors for which complementing the state reverses the answer. All three causes therefore agree on those logs. After an intervention the sensor may respond differently. When the real state is $x$, write $C x$ for its bitwise complement, $f$ for the sensor and $A$ for an action sequence. The three predictions are

$$
f(Ax),\qquad 1-f(A(Cx)),\qquad f(C(A(Cx))).
$$

Only the chosen experiment produces observations. The interface passes a sequence and round number to the [simulator](probe_bench.py) and gets back the five bits. The first sequence is identical across matching trials. A follow-up can depend on the earlier readings.

## What the model learned and what we supplied

The five earlier models supply learned sensor tables and the two internal memories with matching initial comparisons. The [action simulator](probe_world.py) randomizes action identifiers in each world. Training uses 31 examples per state and action, with a trusted starting code and 10% independent noise on each successor bit. The [binary logic learner](logic_rules.py) recovered all 480 transitions across five worlds from 14,880 individual actions. Every state and primitive action was covered. Training supplied no fault diagnoses, correct experiments, or multi-action examples.

The [planner](probe_policy.py) extends the project's [context equivalence argument](../docs/context.md). An experiment is a context. Two explanations with the same response to every available experiment share a signature. We supplied the idea of looking for a disagreement, the fault types, the search procedure and the voting rule. The learned transition and sensor functions determine which action sequences separate the explanations. The model is choosing and composing experiments within that design space.

A breadth-first search keeps a pair of predicted states, one for each possible physical starting state. Each available action updates both. Revisiting the same pair cannot reveal a new future signature in this deterministic simulator. With eight states there are at most 64 ordered pairs, so the search can certify that no sequence works without imposing an arbitrary length cutoff. It returns a shortest distinguishing sequence, breaking ties by menu order. This greedy choice need not minimize the entire future decision tree. The finite bound depends on the small known state space and fixed sensor. It gives no general solution for arbitrary systems.

## How much did planning help?

We first compared world change with output reversal. The two cases had equal weight at every opening. This is a deliberately balanced comparison, with shared sensor noise across matched cases. It does not estimate the prevalence of real sensor failures.

| Strategy forced to answer | Correct out of 17,520 | Accuracy |
|---|---:|---:|
| Keep reading without intervening | 8,760 | 50.00% |
| Random actions with the planner's sequence lengths | 12,776 | 72.92% |
| Search only single actions | 15,912 | 90.82% |
| Search learned action sequences | 16,733 | 95.51% |

For a test with identical predictions, a fixed guess gets one of each pair right. The random sequence uses the same number of actions and the same noise as the planned sequence. It receives the planner's length for free. The single-action control takes the shortest test if it has length one and otherwise guesses. The results use one seeded random draw per opening.

One action sufficed in 7,304 openings. Two were necessary in 835, and 621 had no separating sequence on their menus. When abstention was allowed the planner answered 16,278 of 17,520 trials and got 98.98% of those answers right.

## When every available frame of reference changes

| Explanations and equipment | Correct | Wrong | Open | Answered |
|---|---:|---:|---:|---:|
| World or output reversal | 16,112 | 166 | 1,242 | 92.91% |
| World or input reversal | 0 | 0 | 17,520 | 0% |
| All three, reversible moves only | 8,056 | 166 | 18,058 | 31.29% |
| All three, add one physical reference | 24,760 | 410 | 1,110 | 95.78% |

For each ordinary action $a$, $a(Cx)=C(a(x))$. Composition preserves that property. As a result, the world-change and input-reversal explanations agree after **any** sequence of ordinary actions. Even a policy that chooses later experiments based on earlier results gets the same observations in the two worlds under matched noise. When only those two explanations were available the planner made zero queries.

With all three explanations, the model could often isolate the output fault. Distinguishing the other two required breaking the symmetry. We added one control with a stable physical meaning, setting a particular bit to zero. The planner learned how to use it from the same single-action training. It ran a second experiment in 16,348 of 26,280 trials and got 98.37% of answered trials right. Accuracy over all trials was 94.22%. The most complex chosen sequence used five actions. A control may affect a bit the available sensor cannot see, leaving some cases unresolved.

### What if that reference changes too?

We [replayed](probe_stress.py) the world-change decisions in a stationary system whose sensor inputs and controls both used the reversed frame. A command $a$ became $C a C$, so a command to set a bit to zero physically set it to one. Every one of the 82,505 readings requested along those 8,760 trajectories matched the world-change case, including the adaptive second experiments. The planner still assumed a trustworthy control and called 8,189 cases a real change. It labeled 81 as output faults and 72 as input faults, and left 418 open.

The available evidence identifies only what those explanations share. There could still be a physical difference between them. Adding the missing coupled-fault explanation would let the model acknowledge this ambiguity, but deciding between them requires an observation or intervention with a different response.

## Limits and reproduction

The study starts from an existing ambiguity in a resettable three-bit simulator with known fault families. A wrong majority permanently eliminates a candidate. More realistic tests should allow persistent errors, costly or irreversible actions, and learning which fault families to consider. The calculations use Boolean states and integer tables. There is no neural-network retraining in this experiment.

Use Python 3.12 and NumPy 2.3.5 at the repository root with the earlier binary checkpoints.

~~~sh
python binary/probe_bench.py --out runs/probes
python binary/probe_stress.py --out runs/probes
python binary/probe_verify.py --out runs/probes
python -m unittest discover -s binary -v
~~~

The [independent verifier](probe_verify.py) computes distances over all ordered physical state pairs. It checks feasible actions, shortest distinguishing lengths, original histories, matched choices, readings, surviving explanations and counts in the four main conditions. The 87,600 trials reuse 8,760 underlying openings. Two runs produced identical JSON and per-trial archives. The repository includes the aggregate results and learned operators. Running the commands regenerates the traces.
