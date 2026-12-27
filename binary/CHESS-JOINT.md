# 155 · Which combinations of facts change the better chess move?

**Where the owner's math enters.** Retain the [154 contextual player](CHESS-REPAIR.md) as a frozen evaluator. On actual positions test two alternative actions from the same history. Ask about joint outcomes on an ordered move and reply. Use a counterexample to an additive representation to propose a product and check it on later, separate evidence. Only supported terms can reverse the search choice. This is an empirical adaptation of [variable invention](../research/bqp-cancellation-geometry/sudoku/invention.md), [finite context tests](../docs/context.md) and [ordered probes](PROBES.md). It does not apply the exact polynomial reconstruction theorem to noisy wins and losses.

[Player](chess_joint.cpp) · [Tests](test_chess_joint.cpp) · [Run](chess_joint_run.py) · [Referee](chess_joint_match.js) · [Replay](chess_joint_audit.js) · [Design review](../desk/155.md)

## What changes on the board

1. The archived 154 player (seed 22, accepted round 304) searches every legal move with a full root window. Keep its first two candidates and scores. No more than **585** units may separate them. This is the frozen pooled pawn value, `order[1]`. Leave terminal, mate, forced and wider decisions alone.
2. Try each candidate on a copy. Record what changed and examine every legal reply on another copy. A reply that **both takes a piece and gives check** differs from one reply that takes it and another that gives check. Preserve those two cases separately. No future move or Stockfish score enters the decision.
3. During training, play both continuations to the result with the same frozen policy and tie stream. Learn which differences predict the better continuation. During a match there is no rollout to the end. Use only the frozen tables, search and legal reply probes.
4. Return the runner-up only when its learned comparison is strictly favorable. Ties and missing evidence leave the old move in place. When a move changes, reproduce its principal variation and verify its original search score. The two reported scores are still the base evaluations. They are not rewritten to justify the switch.

The new component chooses between two candidates. It cannot rescue a move the old search ranked third. The original movement generator, alpha–beta and capture search are supplied. This is additional training on an existing chess model. No human games, opening book, older 30-value player, Stockfish annotations, gradients, floating-point model arithmetic or backpropagation.

## The supplied observation language

Black is viewed from its own end. These are supplied binary questions. The learner searches for useful combinations of them. No named chess strategy or recommended answer is attached.

| Stage | Facts |
|---|---|
| Current turn | In check, at most 16 tokens after the move, ahead by frozen static evaluation before moving |
| Candidate | Six coarse classes recovered in 154 (pawn, knight, bishop, rook, queen, king), capture including en passant, check, forward rank change, castle |
| Contacts | Origin attacked, origin defended, destination attacked, destination defended, supported by a pawn at destination, moving token contacts at least one enemy, contacts several enemies, guards a friend, ends within two king steps of the enemy king, opens a new contact for another sliding piece, total friendly contact count increases |
| Possible reply | Captures, removes the mover, gives check, lands on a square attacked by us, lands on a square protected by them, contacts the surviving mover, contacts another surviving non-king piece, ends within two steps of our king, advances, moves a pawn |

Contacts include the first blocker and can include pinned pieces. Only legal moves are played. For each candidate the reply relation records the existence of each effect and of every two-effect conjunction **on the same reply**. This is a binary projection of a finite relation. Order, frequency and the opponent's actual choice are not part of these support questions. The 154 player retains its own normalized movement classes. No new exact equivalence of complete chess positions is claimed.

## Measuring an interaction

Generate 6–10 random legal opening plies. Advance the frozen player zero to 47 more plies at depth two. At **one** proposed position use depth **four** with the same history-derived tie seed as live play. Discard ineligible positions. Both branches use depth two after the fork, the same independent tie stream and the 154 training cap of 240 plies after the opening. Count cutoffs separately. Evaluation games have no training cutoff.

A win, draw or loss is +1, 0 or −1 from the original mover's side. Let Y be the first result minus the second. The two actions receive Y and −Y. Those are two readings from **one** fork. The two rollouts can diverge after the first move. This measures a contrast under one rollout policy and a supplied choice of rival move. It cannot establish that a particular feature caused a win.

Reject repeated opening keys and repeated fork keys among retained examples. Hash each opening into one of ten buckets with a fixed salt of 155. Five buckets fit, three confirm, two test. Both branches always stay together. A 64-bit board key has a small collision risk. Downstream positions can recur. The split prevents direct reuse of a retained fork or opening, not all possible transpositions.

For binary facts X and Z let m00, m01, m10, m11 be the four empirical means of the signed result for the two facts. Any sum of two functions of one fact has

```text
C = m11 − m10 − m01 + m00 = 0
```

An observed nonzero contrast proposes a term. The corresponding centered product is +1 when the two bits agree and −1 when they differ. Two reply facts can also propose a separate term comparing simultaneous versus separate-only replies in the 11 cell. This term is +1 for simultaneous, −1 for separate only, zero outside 11. An ordinary product of two possibility bits **does not** require a single reply witnessing both.

- Require at least 32 distinct forks per required cell in both fit and confirmation. When pooling the two 11 subcells use the larger distinct count as a conservative lower bound. Require the direction of the contrast to repeat using exact integer cross products. Zero or unsupported terms have no effect.
- Use 4,096 units per outcome. The reference lead is eight times the nonnegative fitted mean Y for the score-gap bin (zero or up through 1/16, 1/8, 1/4, 1/2 or one pawn). An unsupported bin cannot change a decision. In that scale a bit contributes four times its difference of conditional means, a centered product contributes C, and the same-reply term contributes twice the difference within 11. Multiply each coefficient by the difference of its term between the two candidates. Integer division truncates toward zero.
- First consider individual bits. Then consider products and same-reply contrasts. Within each stage order candidates by the reduction in squared prediction error on confirmation. Recheck each against the currently accepted terms and retain only a strict reduction. A fact may occur in at most one accepted interaction. Clip predictions to the possible outcome range when measuring squared error. This compares fixed tables. No coefficient is numerically nudged.
- Save a witness fork ID for every interaction cell, a support bound and signs from both sets. IDs are local generation indices reproducible from the seed and frozen checkpoint. Multiple testing can fit chance structure during confirmation. Only after saving and reloading the frozen model, evaluate the untouched forks once. Report better, worse, ties, switches, gain in doubled game points and prediction error. Neither confirmation nor test is a second independent training run.

The C++ player uses integer operations throughout, including 128-bit products for the mixed contrast, ordered sets for deduplication and integer seconds for the clock. The maximum two million proposals bound count products and error sums. The Python launcher and JavaScript referee are external. The referee uses integer-valued Number move codes and BigInt timing. Stockfish 19 is an external opponent.

## What counts as helping

| Player | Information allowed |
|---|---|
| Full | All facts and accepted interactions |
| Single | Identical lead and individual terms from full, including reply facts. Suppress every interaction |
| Immediate | Refit with the same forks and procedure using the 24 facts available before the reply probes. Products allowed. The original depth-four search remains |
| Base | The exact frozen 154 choice without the new comparison |

Use one 900-second collection run, 13 threads, seed 15522. Fitting and verification add time. The four arms play 640 rated games each and full alone plays 384 skill games. Use the 154 openings and colors, 128 games per setting, one thread per player, Stockfish 19 with 16 MiB hash and 50 ms per move. Run two opening chunks per player together at each rating. The skill checks use eight chunks of full. No score-based stopping. The original 154 score of 635 half-points is historical. The matched base is the main comparison.

Record eligibility, matching evidence (supported bin and at least one active term that differs), actual switches and elapsed time per decision. The audit replays all games. It compares 256 fixed prefixes on the full player's games across arms and requires every base move, runner-up, score and predicted line to equal a separate execution of 154. The examples include all active terms and which candidate they favor. These describe the numerical choice without claiming a verbal thought process.

A positive total, a changed move and a convincing lead answer separate questions. Use the [two prespecified spread estimates](../desk/155.md#astra-response-to-review), pairing colors and then also grouping repeated openings across ratings. Require a lead of at least twice both spreads to call an advantage shown. This is a descriptive guard against reading too much into one sweep. Multiple comparisons and reused openings limit generalization. No human rating is inferred.

## Local checks

Use a fresh working directory for outputs. Real matches additionally need the owner's verified 154 file and original Stockfish build. The following checks use neither.

~~~sh
mkdir -p runs/155-check
g++ -std=c++17 -O2 -pthread binary/test_chess_joint.cpp -o runs/155-check/check
runs/155-check/check runs/155-check
node binary/test_chess_joint_match.js
node binary/test_chess_joint_audit.js
python3 -B binary/test_chess_joint_run.py
~~~

The C++ tests include a case with identical marginal observations and different joint consequences, rejection of unconfirmed contrasts, en passant, mate protection, a real search switch and checkpoint round-trip. Mock engine tests validate match records, interruption handling and the complete 2,944-game protocol. They provide no playing score.
