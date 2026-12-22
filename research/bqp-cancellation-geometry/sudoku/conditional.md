# Can we prove that one move is safe?

[Research solver](conditional.py) · [Eleven conditional maps](conditional_198.json) · [Replay](conditional_checks.py) · [Counts](conditional_checks.log) · [Comparison](conditional_panel.log)

## The target for a universal proof

For a square-box Sudoku of side n there are at most n³ placements. Keep a list of allowed digits in every cell. Call deleting a listed placement **safe** if at least one completion survives whenever there was one before. A safe deletion can discard many solutions.

**Sufficient progress lemma, still open for our algorithm.** Suppose a deterministic polynomial-time procedure, on every feasible unfinished state it reaches, either produces a verified completion or identifies a safe deletion. Suppose each update, including any auxiliary state, has polynomial cost and size in the original input. Then there is a polynomial-time solver for generalized Sudoku.

**Proof of the implication.** Repeat at most n³ times. If the lists become singleton, verify that grid. Stop on failure or on an empty list. Accept only a verified completion. The progress hypothesis precludes failure on feasible inputs and induction preserves feasibility. Infeasible inputs cannot produce a verified completion. For a procedure with a proved polynomial clock even an arbitrary failure response on infeasible inputs is enough. This is why the missing result concerns progress on *solvable* instances. Without the guarantee, failure must still be reported as unknown.

Conversely a universal polynomial solver for completion with candidate lists could give a safe deletion simply by finding one grid and deleting a placement outside it. The reformulation isolates the missing guarantee. It does not by itself lower the complexity of the task. See [Yato and Seta on Number Place](https://scispace.com/pdf/complexity-and-completeness-of-finding-another-solution-and-35honna3d2.pdf) and the [generalized Sudoku complexity summary](https://www.cs.purdue.edu/homes/dickeye/games-atlas/catalogue.html).

## A proved move beyond global symmetries

The [preceding experiment](maps.md) reached a state with 198 completions. No weight- and conflict-preserving permutation can move a choice to a conflicting alternative there. The conditional rule below can do so.

**Example.** In that state 37 completions place 1 in row 4, column 1. The first certificate moves those completions to ones with 6 there. Its effect on other cells depends on the input values. The solver computed the rule before it knew any completion. Later enumeration showed the 37 inputs have two distinct images, both among the 161 surviving grids. Neither the counts nor the images are needed to certify the deletion.

**Setup.** Use one event for each available placement. Each cell requires one event. Two events conflict if they violate a Sudoku requirement. Pair filtering can strengthen this relation. For each pair under consideration it asks whether the pair has a common compatible option in every requirement. Every completed grid provides its own supports, so filtering never removes a real completion. A cell-by-cell choice avoiding all current conflicts satisfies Sudoku. In each unit n entries are chosen from n symbols with no repeats. The same argument applies to explicit binary constraint networks with one choice per variable.

**Conditional deletion theorem.** Take two different options a and b in one cell. Condition on a by keeping only its compatible options, then run pair filtering again. Write S for the surviving options and C for the resulting compatibility relation. An empty branch proves a impossible. Otherwise suppose a function f on S satisfies three tests.

1. Each image is currently allowed in the same cell as its input.
2. The image of a is b.
3. Every pair compatible in C has images compatible in the current state before conditioning.

Then deleting a is safe.

**Proof.** Any current completion containing a survives the restriction. Its options form a compatible set in C. Their images choose one option per cell, and test 3 rules out every forbidden pair. Test 2 excludes a from the image. All completions without a can be left alone. No inverse is needed. Fixed events compatible with every remaining event can be omitted from the calculation and restored unchanged. Each certificate is checked on the current state before making the next deletion.

This extends the use of the [directed repair test](transforms.md). The older generator tried one predetermined replacement for each displaced value. Here each possible input gets a menu of outputs. We filter the desired destination branch as well, then remove images that lack support in another input's menu. Any actual map into that filtered branch supplies its own supports. On ties the implementation tries a single continuation, preferring to preserve an input when available. Failure to construct a map has no logical consequence. Only the three direct checks authorize a repair. The implementation skips maps that give just one output per cell, to avoid counting a constant completed grid as a discovery. This syntactic test alone does not establish distinct images on real solutions.

**Cost.** With N placements there are at most N² ordered seeds and at most N² image choices per seed. Each strict update shrinks a menu. The greedy continuation never retries a previous decision. Pair filtering only removes choices or pairs. These operations, including direct verification, are polynomial in N. Every successful round deletes at least one placement. The [global prefix](map_search.py) also has polynomial cost. The solver can still return unknown.

## Why the final binary step is a proof

**Binary extension lemma.** In a nonempty pair-closed state with at most two options per cell, every compatible partial selection extends to a completion.

Choose any unfilled cell. If no option is compatible with the partial selection, each of its at most two options has a blocker among the selected events. Two blockers lack a common support in this cell. If one blocker suffices it lacks support even paired with itself. Both contradict pair closure. With an empty partial selection any option is available. Add a supported choice and repeat. Thus the algorithm can finish without exploring alternative completions.

It also suffices to find one placement whose restriction survives filtering and has at most two options per cell. Testing all single placements is polynomial. Failure to find such a restriction says nothing about feasibility.

## Certificate and scope

The saved grid is [case 0 with four erased symbols](map_grid.log). The solver first uses the previous global pass, verifying six maps. The replay checks that its input agrees with the earlier event encoding. Then the conditional pass makes eleven deletions, leaving four cells with two choices each. The binary lemma yields a verified grid. No original-grid search, enumeration or solution count is used in generating the certificate.

| After step | Completions remaining | Distinct images of affected completions |
|---|---:|---:|
| Global prefix | 198 | |
| 1 | 161 | 2 |
| 2 | 141 | 2 |
| 3 | 126 | 4 |
| 4 | 96 | 2 |
| 5 | 62 | 2 |
| 6 | 54 | 2 |
| 7 | 46 | 2 |
| 8 | 18 | 2 |
| 9 | 9 | 9 |
| 10 | 4 | 2 |
| 11 | 2 | 2 |

The [checker](conditional_checks.py) replays the supplied changes without running conditional discovery. It rejects a damaged certificate. A separate exponential audit enumerates the residual completions and checks every image and count. Event identifiers are one-based, ordered by cell and then descending available digit at input. Each record gives a source, a target and the changed input-output pairs. Unlisted active inputs retain their values.

**Corollary for the previous obstruction.** For t independent copies of the 198-completion residual, apply each of the eleven maps in one copy and the identity elsewhere. Cross-copy pairs are unrestricted. After 11t deletions every remaining domain is binary, so the lemma constructs a solution. The number of initial completions is 198 to the power t. This gives a linear-length list of moves for the earlier disjoint-union family with known copies. The copies are independent and this proof concerns a constraint network. An embedding into one growing Sudoku remains outside the result.

The combined procedure completed all [eight previous stalls](conditional_panel.log). Four already admitted a binary finish after conditioning on one placement directly after the global pass. The 198 case did not. These are development cases. A separate check against all 288 possible completed 4×4 grids gave 282 feasible and 118 impossible verdicts on 400 small inputs. The first version stalled three times. We added the one-cell finish after observing those three failures.

## Two limits on the proof strategy

**A counting obstruction.** Any repair that produces two distinct images on actual trigger completions requires at least four solutions. The two inputs differ, the two outputs differ, and the two pairs are disjoint because of the trigger cell. In the 4×4 puzzle 0200000003100000 the first reductions leave three solutions. No such genuinely varying repair can exist at that point. A single placement instead reduces the state to singletons. On a uniquely solvable puzzle any safe deletion necessarily removes an option unused by the only solution. A proof requiring a pair of distinct solutions at every step is impossible.

**Hardness of prescribing the move.** For arbitrary explicit binary constraint networks, deciding whether a specified trigger has a pair-preserving repair to a specified alternative is NP-complete, even if the source branch is known feasible. This statement concerns the existence of a function satisfying the three tests, independent of the heuristic that proposes functions.

Membership follows by checking a proposed table in polynomial time. For hardness take an arbitrary generalized Sudoku with one variable per cell, domains restricted by clues, and binary inequalities between peers. Add a dummy value to each variable and one selector with values a and b. Under a require every variable to take its dummy. Under b require every variable to take a real digit. Extend peer inequalities to allow dummy pairs. Add an unconstrained binary variable.

The source has two explicit completions. Any certified repair sends either one to a completion under b, hence solves the Sudoku. Conversely, given a completed Sudoku, map every dummy to its completed digit, map a to b, and copy the extra bit. This respects every compatible source pair and has two distinct images. Sound pair filtering cannot remove either source completion or a valid target completion. If b is filtered out, the prescribed move is unavailable. The construction is polynomial and uses a general binary network with a selector. It does not prove hardness for a prescribed pair on an ordinary Sudoku grid or for choosing *some* productive rule.

**Open question.** Can a deterministic polynomial procedure always identify at least one deletable option or a constructible restriction in every feasible residual it reaches? A completeness argument needs to cover states with one solution as well as states with many. The positive results above prove soundness and progress on a specified family. They do not prove universal progress.

## Reproduce

From the parent research directory using Python 3.12 with assertions enabled, run

~~~sh
python -S -m sudoku.conditional_checks
python -S -m sudoku.conditional_panel
python -S -c 'import json; print(json.dumps(json.load(open("sudoku/conditional_198.json"))["input"]))' | python -S -m sudoku.conditional
~~~

The experimental solver accepts a flat JSON grid with zero for blanks. It is separate from the app and the existing adaptive solver.
