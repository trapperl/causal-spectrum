# Can equivalence classes guide the choice of a move?

[Spectrum Chess](ECHO.md) · [Policy](rail_choice.h) · [Trainer](rail_choice.cpp) · [Checkpoint](../results/spectrum/rail/choice.txt) · [Benchmark](rail_compare.js) · [Scores](../results/spectrum/rail/choice-scores.json)

The original [integer model](echo.cpp) uses [contextual equivalence](../docs/context.md) to predict board changes, then chooses a move using a tree. We tested a replacement selector under the same frozen board model and the same practiced value adjustment. A second comparison changes only whether contexts with equivalent distributions can borrow evidence from one another. This separates the effect of sharing from the move-ranking formula, features and hyperparameters.

## Result

**Keep the existing tree for play.** The grouped selector scored fewer points and predicted fewer human moves in both previously published suites. It proposed fewer illegal moves, but the same selector without pooling did slightly better on this measure. The two suites use separate players and eight-half-move opening positions. Neither was a new benchmark for this project.

| Suite and selector | Match points / 512 | W / D / L | Correct legal first choices | Illegal before filter |
|---|---:|---:|---:|---:|
| Original · tree | 364 | 262 / 204 / 46 | 6,435 / 17,127 | 909 |
| Original · grouped | 348 | 243 / 210 / 59 | 6,308 / 17,127 | 743 |
| Original · local | 342 | 237 / 210 / 65 | 6,311 / 17,127 | 738 |
| Follow-up · tree | 351 | 243 / 216 / 53 | 6,724 / 17,826 | 958 |
| Follow-up · grouped | 333 | 222 / 222 / 68 | 6,551 / 17,826 | 848 |
| Follow-up · local | 334.5 | 222 / 225 / 65 | 6,557 / 17,826 | 845 |

Compared with the tree, grouped play improved 41 original opening blocks, worsened 54 and tied 33 (p = .218). In the follow-up it improved 39, worsened 59 and tied 30 (p = .0544). Both point estimates favor the tree. Neither match comparison resolved a difference at .05. For human move predictions, grouped did better on 93 games and worse on 127 in the original set (36 ties, p = .0259). It did better on 93 and worse on 130 in the follow-up (33 ties, p = .0157).

**What did class sharing itself add?** Grouped beat local by six points on the original suite (24 better openings, 11 worse, 93 tied, p = .041). The gain did not repeat. Grouped lost 1.5 points on the follow-up (14 better, 19 worse, 95 tied, p = .487). Against local, sharing changed only 93 and 101 legal first choices, reducing correct predictions by three and six. Single changes can lead to very different games. These are exploratory paired comparisons with no multiple-testing adjustment. They show no reliable advantage from borrowing evidence between identical empirical distributions in this selector. The shared board-transition model is fixed throughout, so this comparison says nothing about its value relative to other transition learners.

## From demonstrations to a choice

For each legal alternative in 196,121 demonstrated positions, forecast the next board with the frozen Echo transition memory. Derive the same 40 candidate features as the original tree. The selector uses fixed projections of those features. For example, it can remember where a piece is going and the phase of play, or whether a capture responds to a move on the same square. It has no engine labels, search, ratings or end-of-game results during its imitation fit.

Each projected context accumulates four counts over the 5,807,366 candidates.

1. The human played something else.
2. The human chose this move and the next reply landed on the same square.
3. The human chose this move and the next reply landed elsewhere.
4. The human chose this move at the end of the record.

Training alone uses the next recorded reply. We have no observation of what a human would have done after a rejected move. The distribution therefore includes the rejection count. It predicts observed choices and continuations under the demonstration policy, without estimating counterfactual win rates. A recording can end for reasons other than mate.

Within each projection, divide each observed count vector by its greatest common divisor. Equality of the resulting rows is exactly equality of all empirical outcome probabilities. Store the common row once, retaining every address and divisor. This makes the grouping reversible. For instance, (6, 2, 2, 0) and (9, 3, 3, 0) share (3, 1, 1, 0). A row (9, 6, 0, 0) has the same acceptance rate but a different reply distribution, so it stays separate.

There are 42,110 observed addresses and 16,742 distinct distributions counted within projections. 27,456 addresses have a peer, including 13,264 with evidence for both rejection and acceptance. Training reads back the checkpoint, expands every address and verifies all counts against the original evidence. The file contains 478,776 bytes. Every projection reconstructs the same totals of 5,611,245 passed-over candidates, 25,423 choices followed by a same-square reply, 167,646 followed by other replies and 3,052 recording ends.

**Sharing is a hypothesis.** Exact compression by itself leaves every frequency unchanged. For a row with original divisor k and sum of divisors T in its class, the grouped policy weights that primitive row by min(2k, T). The local control uses k. Capping borrowing at one additional copy of each row's evidence keeps a huge class of rare all-rejected situations from swamping the prior. Matching finite-sample distributions do not establish matching population probabilities.

## Integer scoring

With h total acceptances and n total candidates after weighting, the rate is the integer quotient of (65,536 h + s p) by (n + s). Here p is a prior in the same units and s is prior strength. Unseen rows return the prior. The base rate uses prior 2,048 with strength 16, conditioned on mover, victim, destination danger, pressure and special-move indicators. The source danger projection refines it with strength 32.

Six further distinctions add evidence relative to their own coarser contexts. Each coarse rate uses the same starting prior and strength 16. The next rate uses the coarse rate as its prior. Four stages of play are defined by half-move thresholds 12, 32 and 72. The code lists the precise feature combinations, including the shared coarse context for the first and fifth rows.

| Additional distinction | Strength | Weight in eighths |
|---|---:|---:|
| Reply to the last destination | 8 | 6 |
| Best threatened tile | 12 | 7 |
| Destination within phase and tactical context | 24 | 3 |
| Coordinate move within phase and urgency | 16 | 3 |
| Least attacker and local balance of attackers | 16 | 7 |
| Distance to king and centrality | 24 | 2 |

For each row subtract Echo's integer log score for the coarse rate from the corresponding refined score. Multiply by the listed weight, sum, divide by eight toward zero and add to the log score of the refined base rate. Clamp the result to 0 through 4,096. The practiced player adds twice the original signed self-play value on the predicted grid. Ties use ascending packed move ID. Overlapping projections yield a ranking heuristic, not a calibrated probability. The same 2,048 earlier practice games informed both selectors. Only the tree was used to generate them. We did not retrain the self-play evaluator.

**Selection budget.** We used the original 64 development games, 4,470 decisions, for two batches of eight weight vectors with four strength multipliers each. The best grouped top-one legal accuracy was 1,606, tied with the corresponding local control. The frozen tree achieved 1,628. The grouped and local policies differed on 31 legal first choices in development. Initial strengths (32, 48, 96, 64, 64, 96) used multipliers 1/4, 1/2, 1 and 2. The two batches, in order, were

~~~text
7 7 4 4 6 3      8 8 4 6 4 2      8 8 6 6 4 4      8 8 5 7 6 5
6 6 3 4 4 2      6 7 5 6 6 2      9 9 4 8 5 2      8 7 5 7 7 1
6 6 3 4 4 2      5 5 2 4 4 1      5 5 3 4 6 1      4 4 2 4 4 1
5 6 2 5 5 1      6 7 3 3 7 2      4 7 2 4 6 1      6 7 2 5 3 1
~~~

No gradient updates are used. A projection has at most 5,807,366 samples. A class cannot exceed that many, including borrowed support. All counts and doubled scales fit signed 32 bits. The smoothing numerator is below 65,536 × (6,000,000 + 32), using signed 64 bits. Log differences have magnitude at most 4,096. Weighted totals have magnitude at most 28 × 4,096. The [practiced adjustment bounds](ECHO-PROTOCOL.md#integer-contract-before-scoring) still apply. External Node referee, fixed opponents and reporting are outside the native arithmetic audit.

## Equal-information comparisons

Use the [original experiment](ECHO-PROTOCOL.md) and [second sample](ECHO-FRESH.md). Both are now existing benchmarks. The [choice policy and harness](https://github.com/trapperl/causal-spectrum/tree/5bdfa7b9d6be61f9062aa9a7f184ac308cf7f319/binary) were frozen before scoring this comparison. The old tree's results were already known.

At each human position, rank the original geometric candidates, then apply the same legal filter. Replay the frozen tree and check against its previous predictions by game and its aggregate leading-move, illegal and top-three scores. Record each selector's legal hits per game. The extra groupedWatch row omits the practiced adjustment. Only practiced versions enter matches.

For each set of 128 openings, both new policies play the same frozen Chess Lab imitation player and the same capture heuristic in both colors. Use the archived tree outcomes and identical scoring, grouping four games per opening for the paired two-sided sign test. The score file stores the outcome of every game from the tested selector's perspective, first by opponent, then by opening, White before Black. Each trace digest also covers all moves and terminal reasons. A deterministic rerun checks exact replay. The comparison uses no opponent search or additional fine-tuning. The two batches are separate checks of ranking against shared opponents, not direct matches between the selectors.

### Reproduce

For a quick independent [check](rail_choice_check.py) with the committed evidence, run `python binary/rail_choice_check.py`. This reconstructs the aggregate counts and recomputes all paired scores from the archived outcomes. It does not rerun the opponents. The commands below also rerun all grouped and local matches and regenerate their trace digests.

From the repository root, use the [original input preparation](ECHO.md#reproduce-on-cpu) through generating the training rows and the [second population](ECHO.md#repeat-the-fresh-player-check) through obtaining its human records. The trainer loads the committed integer Echo state. No extra practice run is required.

~~~sh
mkdir -p echo-repeat/choice
g++ -std=c++17 -O3 -mgeneral-regs-only binary/rail_choice.cpp -o echo-repeat/selector
echo-repeat/selector fit echo-repeat/choice echo-repeat/train.txt
cmp results/spectrum/rail/choice.txt echo-repeat/choice/choice.txt
node binary/rail_compare.js echo-repeat/selector echo-repeat/data echo-repeat/choice
node binary/rail_compare.js echo-repeat/selector echo-repeat/data echo-repeat/choice echo-repeat/fresh-games.json
cmp results/spectrum/rail/choice-scores.json echo-repeat/choice/choice-scores.json
~~~

To check the arithmetic and the stored evidence independently of the first fit, run

~~~sh
PYTHONPATH=binary python - <<'PY'
from pathlib import Path
from echo_check import source_check, code_check
for name in ["echo.cpp", "rail_choice.h", "rail_choice.cpp"]:
    source_check(Path("binary", name).read_text())
print("Inspected", code_check(Path("echo-repeat/selector")), "instructions")
PY
echo-repeat/selector check results/spectrum/rail echo-repeat/train.txt
~~~
