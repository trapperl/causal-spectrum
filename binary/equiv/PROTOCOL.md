# Giant equivalence test, Connect Four

Fixed before the full run. Pilots used exam seed 77 and small runs. The smoke run scored part of exam seed 990077, so the full run uses 991177, never scored before.

**Question.** Does merging states that predict the same outcomes under every next observation help a gradient-free integer learner as its experience grows?

**Learner.** `learner.h`. Input is 42 raw squares. No lines, threats, symmetry, search or gradients are supplied. Rules and the exact solver sit outside it. Each player learns only from the results of its own games.

| Arm | Merge rule |
|---|---|
| full | Same outcome counts, within tolerance, in every (square, answer) context |
| tree | Never |
| small | Never, with minimum evidence raised until its states match full's within 5% (up to 4 tries, actual count reported) |
| shuffled | Same group sizes as the full test, membership scrambled among states with similar outcomes |
| marginal | Same overall outcome counts, contexts ignored |

3 seeds, 20 generations of 430,000 games, all experience kept, 8 machines per player, 10% random moves, random openings of 0 to 36 plies.

**Score.** 10,000 solved positions (16 to 28 plies, no immediate win, choice matters). A mark is a move that keeps the best possible result. Paired by position, averaged over seeds. A gain needs two standard errors over positions and the same sign on all three seeds.

1. full beats shuffled.
2. full beats small at matched states.
3. full is no more than 1 point below tree, with at most half its states.
4. full improves from generation 10 to 19.

Report whether full beats tree outright, plus 10,000-game matches. Positions are shared across seeds and there are only three seeds. All results are reported, including misses.
