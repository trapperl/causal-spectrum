# When can a consistent memory still be wrong?

**The model asked for new evidence in all 2,498 ambiguous trials. It skipped the other 2,622.** In the ambiguous group, the initial memory already fit every visible measurement. It was correct in 1,249 trials and incorrect in the other 1,249. The initial evidence gave the model no way to tell which half it was in.

The model could recognize when verification was needed. It could still reach the wrong conclusion. With a 10% chance of error per additional reading, it corrected 1,238 of the 1,249 false but consistent memories and mistakenly changed 16 of the 1,249 true ones. Across all 5,120 trials it ended with 5,093 correct memories.

[All conditions and counts](evidence-results/evidence.json) · [One learned policy](evidence-results/11.json) · [Previous memory experiment](RECOVERY.md) · [Reproduce](#reproduce)

## One pair of histories

In world 11, the stored memory is 001 in both trials. The bits record a visual lane, the latest tone and whether pad B has been tapped an odd number of times. The true state of the first history is 001. In the second it is 110. Both give exactly the same three pairwise comparisons. A fourth visible sensor can also agree in both cases.

Comparing the first two bits another hundred times cannot distinguish those states. A sensor that responds only when both bits are on could distinguish them. In these experiments we call a measurement informative when the remaining possible memories predict different readings. A new device can still duplicate the evidence already available. Whether its errors are independent is a separate question.

## What the model had to discover

We supplied nine simulated sensors. Three test pairwise differences. For each pair of bits x and y, two additional sensors test whether both are on or whether x is off while y is on. The [simulator](evidence_world.py) changes the order and polarity within each family and varies which bit is x. The model sees only numbered readings. There are no flags saying which measurements are informative or which memories are wrong.

The [trainer](evidence_train.py) uses the five frozen [binary sensory models](SENSES.md). In each world, 768 intact histories provide stored memory and noisy sensor observations. A separate 512 histories per world are used for validation. We reused the [logic search](logic_rules.py) to predict sensor readings from three memory groups and estimated the shared error rate on the validation histories. The model recovered the nine sensor functions in each world. The original sensory models had supervised training. The new policies receive no mistake or verification labels.

We compared two routes to learning when to ask.

- **Learning from experience.** The [example-based policy](evidence_experience.py) learns a decoder for each starting pattern and action. It can stop or sample any one sensor 1, 3, 5, 7 or 9 times. On validation histories it selects the action minimizing mistakes plus a charge for each extra sample. It receives no list of alternative memories or rule saying when to ask. Each world had 36 distinct starting patterns. It learned to ask for 12 of them.
- **Using equivalence.** The [verification policy](evidence_policy.py) applies the project's [context argument](../docs/context.md) to the learned sensor functions. It collects the stored states that agree with every visible measurement. A unique state settles the question. For two survivors it can request a measurement on which their predictions differ. It rotates among equally informative sources. If no measurement can distinguish them it retains the prior memory and marks it unresolved. An empty set or more than two candidates also leads to abstention in this implementation.

We supplied the actions, the equivalence test in the second method and the cost of mistakes. A wrong decision costs 100 units in the main run. A reading costs one unit, with at most nine extra readings. An integer calculation works backwards from the limit to compare the expected cost of stopping with the cost of another sample. It assumes equal prior odds for the two survivors and independently noisy readings of equal reliability. The model uses the estimated reliability to select when to stop. On these data it usually stopped after two agreeing readings. This is a small decision problem over eight familiar states.

## What was held out

The [input builder](evidence_inputs.py) takes 512 longer histories from each world and constructs an opposite physical state by changing a light, the last tone and one tap. Each of the 2,560 pairs starts with the same saved memory. We score against the intact 11 recurrent bits for one twin and the opposite 11-bit state for the other. The same four sensors are visible to both twins. Their values are initially exact. Three are pairwise comparisons and one is randomly chosen from the six other sensors. The supplied sensor count stays fixed, so merely counting readings cannot identify the hard cases.

In 1,249 pairs the four readings are identical across twins. In the other 1,311 pairs they distinguish the two states. Thus 1,311 trials have a uniquely supported original memory, 1,311 have a visible contradiction and 2,498 have two equally consistent possibilities. In the last group, both policies selected an informative sensor on the first request in every trial. The paired design is deliberately balanced. It does not estimate how often memories fail in natural data.

## Results with 10% noise on additional readings

| Decision method | Trials with a request | Extra readings | Correct final memories | Previously correct memories changed incorrectly |
|---|---:|---:|---:|---:|
| Use starting evidence only | 0 | 0 | 3,871 | 0 |
| Recheck existing sensors nine times on ambiguous cases | 2,498 | 22,482 | 3,871 | 0 |
| Always take one extra reading | 5,120 | 5,120 | 4,870 | 125 |
| Learn actions from examples | 2,498 | 6,786 | 5,002 | 59 |
| Use learned equivalence and stopping | 2,498 | 6,089 | 5,093 | 16 |
| Same method, mistake costs 1,000 | 2,498 | 10,123 | 5,117 | 1 |
| Always take nine extra readings | 5,120 | 46,080 | 5,119 | 1 |

These totals score the actual stored memory, including unchanged memories when a method abstained. The first two rows left all 2,498 ambiguous cases unresolved. The always-sample controls use distinguishing measurements where possible and spend their fixed budget even when the result is already determined. With the main policy, 2,049 of the 2,498 requests ended after two samples. The model needed 2.44 extra readings on average when it asked. After verification it carried the selected memory through 16 further ordinary steps without checks. Both forecasts were right in 5,093 trials.

## Revisiting the false memories

We reproduced the previous two-error experiment at its 48th check. Of 5,120 stored states, 5,111 were completely inverted but consistent with all three pairwise comparisons. The other nine were wrong and contradicted those checks. We supplied exact pair comparisons at that point and paused the state while the verifier requested additional evidence.

| Method | Consistent false memories fixed out of 5,111 | Correct states out of 5,120 | Incorrect edits to already correct states in the separate clean control |
|---|---:|---:|---:|
| Repeat the comparisons | 0 | 0 | 0 |
| Seek informative readings | 5,044 | 5,053 | 67 |
| Seek informative readings, higher error cost | 5,106 | 5,115 | 5 |

Under pairwise evidence alone, **every** state has a complement that fits. The verifier therefore requests additional evidence even for intact trials. The clean control had 5,115 initially correct memories. Its outcomes and those of the two-error branch coincide after active verification because we reused the same physical truths and extra readings and gave neither candidate priority. This is reconstruction from current evidence. It does not identify which earlier event went wrong.

## Where this breaks

- Changing the four visible sensors to two comparisons and two other sensors produced combinations absent during policy training. On the same underlying pairs, the equivalence method asked in 1,026 cases, exactly the ambiguous ones, and finished with 5,111 correct memories. The direct lookup method had no matching entries and abstained on all 5,120 trials.
- When a sensor repeated its first error on every subsequent request, rotating among informative sensors produced 5,052 correct memories. Reusing one source gave 4,870. Neither condition tests errors shared across all devices.
- The main experiment trusts the four initial signals. Corrupting the fourth one 10% of the time lowered accuracy to 4,710 of 5,120, with 282 unresolved cases. A false starting measurement can exclude the truth before a query is chosen.
- The state is held fixed during verification. The world supplies useful sensors, at most two surviving candidates in the main test and well-separated starting signals. These results do not establish a general ability to verify autobiographical memories or discover entirely new sensors.

## Reproduce

Use Python 3.12 and NumPy 2.3.5 from the repository root. The [benchmark](evidence_bench.py) saves requested readings, final states and scores. The [verifier](evidence_verify.py) uses the physical sensor functions to audit choices, recorded observations and final decisions. Run the following commands.

~~~sh
python -m pip install numpy==2.3.5
python -m unittest discover -s binary -v
python binary/evidence_train.py
python binary/evidence_bench.py --workers 3
python binary/evidence_verify.py
~~~

The default directory is `runs/evidence`. To change it pass the same `--out` path to all three scripts. Two runs in separate folders produced byte-identical outputs. The saved reading logs use twice the zero-based sensor index plus its observed bit. A negative entry denotes an unused slot.
