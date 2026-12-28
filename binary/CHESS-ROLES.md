# 156 · Predicting future chess options

**Where the owner's math acts.** [Equality of complete context rows](../docs/context.md) determines which positions share a planning state. The same rule gives the short descriptions used to predict individual options. Extending a rook prediction to a queen is an empirical guess. Agreement across rook examples cannot certify that guess.

[Design and reviews](../desk/156.md) · [Engine](chess_roles.cpp) · [Scorer](chess_roles.py) · [Score tests](test_chess_roles.py)

## Inputs and abstraction

The adapter uses the legal-move primitives of [154](chess_repair.cpp). No evaluator or saved player enters. It supplies all locally legal placements of the white king, white slider and black king, with side to move. No king adjacency, castling, move clock or repetition. A side cannot have left its own king in check. A capture of the slider ends at a single bare-kings draw. Mate, stalemate and indefinite survival follow the [agreed game](../desk/156.md#exact-check-and-actual-play). The graph is complete for these rules. This is a deliberately small world.

Each state initially has a turn and a status (live, checked, mate, draw). Its next role is the pair of its current role and the **set** of child roles. Each column asks whether some legal move reaches the corresponding role. Use exact rows. For every extra class within a parent, keep a local witness with one move into a role its peer cannot reach. No geometry, frequencies, piece values or named tactics enter this comparison. Moves may differ between boards. Multiplicities and random reply probabilities are outside the guarantee.

## Checking the planner

The rook reference uses a queue of won boards, processing each legal predecessor edge. The role solver sees only one option row per class, status and turn. It adds all new forced wins simultaneously at each horizon. On White turns one winning continuation suffices. On Black turns all continuations must be winning for White. The first winning horizon gives the distance. Positions left over are draws. Keep all equally fast wins, equally long defenses or draw-preserving options. Map preferred roles back to all legal move handles reaching them. No fallback.

R2, R4, R6, R8, stable and scrambled use the same first-representative rule. Order by White king, Black king, slider and turn, squares a1 through h8 by rank, White first. The scramble permutes final role assignments inside each initial class. Both shuffles use 154's deterministic integer mixer, ascending groups and descending Fisher–Yates, with seeds 15601 for planning and 15602 for prediction. Never refine after scrambling.

- Count boards with mismatched options, outcomes, distances (including outcome changes), unavailable preferred options and wrong optimal sets. A missing preferred role also counts as a move-set error. Removed and introduced errors compare adjacent refinement depths.
- Symmetry is an audit after planning. Count the orbits under the eight square symmetries. For roles spanning orbits, count terminal roles, playable roles and those with multiple distinct options. If available, give the first playable example, preferring a choice, through aggregate move and option counts only. Several moves may reach one option.
- Packed storage estimates use four bytes per integer. Both sides pay for board offsets and every (move, destination) pair. The raw version adds status and distance per state. The role version adds one membership per state, plus status, distance, offsets and option lists for the role graph. Temporary learning data, allocator overhead and working storage are outside this estimate. Report peak process memory separately.

## Predicting one step beyond the view

R1 stores the root status with a bit set for each reachable status. R2 stores R1 followed by the sorted distinct child R1 values. Names mean the same thing in both games. The predictor gets only this two-ply description. A leaf's status can reveal whether it has legal moves. Neither its moves nor their count or successor statuses are given to the predictor.

Train on every live rook root. Each question names a distinct R2 successor from training. Fit all questions before applying any mask. Agreement requires a unanimous yes or no for the input key. A conflicting or absent key gives unknown. The ordinary majority controls abstain on a tie or absent key.

| Arm | Input and rule |
|---|---|
| R2 | Agreement on the whole two-ply description |
| R1 | Agreement from the first ply |
| flat | Agreement on R1 and the union of second-ply statuses |
| shuffle | Agreement after shuffling training R2 keys within R1 |
| flat_vote | Majority on the flat view |
| R2_vote | Majority on R2, diagnostic only |
| blind | One majority answer per question and turn, independent of the board |

Freeze the model before constructing the queen world. Forecast all questions for every distinct two-ply input before reading any test successor's R2 as an answer. The scorer uses a common mask, keeping only child R1s visible at the root with a live grandchild and two or more known R2 refinements. Report novel targets and missing keys separately. Test outcomes determine which questions have both answers, never the prediction. No refitting. A transfer pass applies only to eligible questions.

[Final scoring](../desk/156.md#astra-response-to-a28) uses Python integer fractions. Question IDs are indices in the sorted training vocabulary. Exclusions show counts in no, yes order. A zero pair means the question was never eligible. Correct, wrong, unknown and changed counts cover scored questions. The best omitted question is the highest R2 score, breaking ties by White first then lowest index. The sensitivity count repeats the score after removing each question in turn. Round for display only.

## Checks

Use C++17 and Python 3.12 with the standard library. The C++ test mode checks a concrete rook split, draws, cycles, tied policies, separation, input invariance, masking and third-ply isolation. A synthetic R3 key containing the answer is a test only. Smoke verifies rook enumeration and R2 counts and exercises the entire pipeline on a synthetic graph with seed 15603. Its scores are fixtures. Only full mode visits queen boards. The launcher requires a fresh output directory. Keep the local count table private and return only aggregate findings as specified in the request.
