# Door world 1 · Does the swap rule find the right states on its own?

**Yes, in every case tested: 17 of 17 expected results, and the independent checker agreed on every pair of histories.** This is a check of the code against the owner's rule on small, fully specified worlds from [168 §8A](../../desk/168.md#a-check-the-mathematics-without-a-fitted-predictor). It is not yet a learned predictor for real images, sound or text.

- **The door:** A and B (click, two wordings) share a state; C (silence) does not. The first test that tells them apart is *press then pull*, found by the program.
- **Revision:** asking for the wording back splits A from B; removing that request merges them again from the same memory.
- **Missing data:** a missing microphone is a different observation from silence, but a missing-microphone history with C's future joins C. A history with an untried action stays uncertified (`?`).
- **Exactness:** 6:2 joins 3:1 and stays apart from 1:3. Two laws with identical per-sense odds but different joint outcomes are kept apart.
- **Controls:** grouping by exact bytes never finds A=B. Readout only, or one step of lookahead, misses the click. Comparing senses separately wrongly merges J and K. If consequences follow the wording instead of the click, the states follow the wording.
- **From episodes:** with random actions and observations only, the door states appear after 100 episodes. A rare difference (1 in 64 at the third step) first gives a provisional A=B, then splits A from B at episode 900 when the evidence arrives.

**Limits.** Exact equality works here because the worlds are small and mostly deterministic. With noisy outcomes, sampled counts will rarely match exactly, so the next step needs a statistical rule for "same so far". The memory is a plain history tree: nothing yet generalizes to unseen histories, composes learned classes or uses W. Those are 168 §3 and §8B.

Code: [binary/door](../../binary/door/README.md). Build line and output below, unedited.

```
g++ -std=c++17 -O2 -Wall -Wextra binary/door/door.cpp -o door && ./door
```

## Complete tables (exact)

| Case | States found | As expected | Notes |
|---|---|---|---|
| 1 Door: click vs silence, two wordings | {A,B} {C} | yes | check ok, 2 rounds, A vs C first differ on: press then pull |
| 2 Add a request to read the wording back | {A} {B} {C} | yes | check ok, 2 rounds, A vs B first differ on: quote |
| 3 Remove that request again (same memory) | {A,B} {C} | yes | check ok, 2 rounds, A and B keep separate counts: yes |
| 4 Microphone missing (D: 50/50, E: like C) | {A,B} {C,E} {D} | yes | check ok, 2 rounds |
| 5 Same outcomes, different odds (1:3, 3:1, 6:2) | {F} {G,G2} | yes | check ok, 2 rounds |
| 6 No data for pulling (H) | {A,B} {H?} | yes | check ok, 2 rounds |
| 7 Same per-sense odds, different joint law | {J} {K} | yes | check ok, 2 rounds |
| 8 A and B differ only at the third step | {A} {B} {C} | yes | check ok, 3 rounds, A vs B first differ on: press then pull then knock |

## Controls

| Control | States found | As expected | What it shows |
|---|---|---|---|
| Group by exact observed bytes | {A} {B} {C} | yes | appearance alone never finds A=B |
| Current readout only, no future test | {A,B,C} | yes | misses the click |
| Look one step ahead only | {A,B,C} | yes | pressing alone shows nothing |
| Case 8 with two steps of lookahead | {A,B} {C} | yes | the third step is needed |
| Case 7 comparing each sense separately | {J,K} | yes | the joint law is needed |
| Consequences follow the wording, not the click | {A,C} {B} | yes | check ok, 2 rounds |
| Checker given a wrong answer (C merged into A) | rejected | yes | 4 disagreements found |

## Learning from sampled episodes

Each episode starts with A, B or C at random, then takes random legal actions. `?` marks a history with an action never yet tried there, so no state is certified.

| World | Episodes | States found | Check |
|---|---|---|---|
| Door | 1 | {C?} | ok |
| Door | 3 | {B?} {C?} | ok |
| Door | 10 | {A?} {B?} {C} | ok |
| Door | 30 | {A?} {B} {C} | ok |
| Door | 100 | {A,B} {C} | ok |
| Door | 1000 | {A,B} {C} | ok |
| Rare late difference | 1 | {A?} | ok |
| Rare late difference | 2 | {A?} {C?} | ok |
| Rare late difference | 5 | {A?} {B?} {C?} | ok |
| Rare late difference | 50 | {A?} {B} {C?} | ok |
| Rare late difference | 75 | {A,B} {C} | ok |
| Rare late difference | 900 | {A} {B} {C} | ok |

| Sampled result | States found | As expected | Notes |
|---|---|---|---|
| Door world after 1,000 episodes | {A,B} {C} | yes | learned from observations only |
| Rare late difference after 20,000 episodes | {A} {B} {C} | yes | provisional A=B split when evidence arrived |

17 of 17 expectations held. All independent checks passed.
