# 118 · Why the two boards work

[Results](report.md) · [Two-board planner](../../binary/scope_coloring.py) · [Signed components](../../binary/scope_components.py) · [Independent check](../../binary/replay118.py)

The two-board construction uses the positions of possible moves. It never needs a spatial guess about the materials. The guarantee below is conditional on the inferred direction sets, a shared material correspondence, the deterministic movement rule and the ability to place grains on reset boards.

## First determine what is free

At calibration a candidate site has one or two surviving labels under the shared correspondence. When at most two grains can propose to an initially empty cell, exactly one is equivalent to odd parity. A fixed sender adds a constant. Two uncertain proposals give an equation fixing whether their choices agree or disagree. The initially occupied cells provide departure constraints as in [116](../116-observe/math.md).

In [117](../117-groups/math.md), the model initially required each uncertain site to be individually invisible. Here it traces the signed equations immediately. An anchored connected component is fixed. In a consistent unanchored component one bit controls all of its sites. Either orientation works because the arrival and departure equations are sufficient at this fan-in. A remaining ambiguity of $m$ independent components therefore represents $2^m$ maps under the unrestricted shared partition. It need not represent that many draws from the particular region generator.

For each component choose one representative origin. Every design identifying all components must place a grain on at least one member of each. Otherwise two maps differing only on that component give identical observations. This proves a lower bound of $m$ placed grains for the extra **single-step reset observations**. It does not count initial calibration costs or cover arbitrary multi-step experiments.

## Two colors for a common pair

Consider one command under which every representative has the same unordered pair of distinct possible displacements $p,q$. Let $d=q-p$. A grain at $s$ can land at $s+p$ or $s+q$. If two different grains could reach the same cell, their origins differ by $d$ or $-d$.

Choose a coordinate $c$ with $d_c\ne0$. In this experiment the displacements lie between −6 and 6, so $1\leq |d_c|\leq12$. Let $t$ be the largest power of two dividing $|d_c|$. It is 1, 2, 4 or 8. Each $2t$ divides 48. Define

$$
C(s) = \left\lfloor s_c/t \right\rfloor \bmod 2 .
$$

Translation by $d_c$ shifts the coordinate by an odd number of bands. Wrapping around subtracts an even number of bands. Thus $C(s+d)=1-C(s)$ everywhere, including the seam.

Put the color-zero representatives on one board and color-one representatives on the other. Use the same command on both. This has two consequences.

1. A grain's two possible destinations have opposite colors. At least one starts empty on its board.
2. Origins competing for the same destination have opposite colors. On either board, each possible landing is private.

If both destinations start empty, the observed landing gives the choice. If one starts occupied, the private open destination filling or staying empty gives the choice. Every representative is therefore identifiable. The two boards use exactly one grain per free component. A single board is attempted first when all representatives together already have full arrival rank.

The [finite check](../../binary/scope_coloring.py) verifies wraparound color reversal on all 48 coordinate positions for **14,028** unordered pairs of distinct nonzero offsets. Widths 1, 2, 4 and 8 account for 7,560, 3,766, 1,792 and 910 pairs respectively. The [tests](../../binary/test_scope_coloring.py) also check dense and sparse observations and a boundary example outside the allowed window. The finite result concerns pair geometry. It does not establish direction discovery on every possible world.

## Check the actual board before spending it

For each proposed panel the learner adds the homogeneous arrival equations to the calibration equations with their constants removed. It counts the resulting unanchored components and their sites. If none remain, the mapping from hidden orientations to arrivals is injective for this schedule. No observed response, including the first one, is needed to determine that. The matched shuffle is checked the same way.

The test works with several possible displacement pairs, even if the simple coloring theorem does not apply. In that case the planner can try different stripes and check the actual rank. A failure to find a full-rank schedule is inconclusive. More than two possible senders to a variable arrival, changing routes, noise or partial observations require a new argument.

## From correct links to future behavior

This additional verification is separate from the frozen score. [The check](../../binary/certify118.py) exercises the 110 graph through the actual input router. Each cell reads its current state, the count of grains targeting it, its outgoing destination's current state and the count targeting that destination. Counts are capped at two. A source grain necessarily contributes at least one proposal to its own destination even if the destination is occupied.

For each command, the empty and obstacle states each allow $3^3=27$ input combinations. A grain allows $3\cdot3\cdot2=18$ because its destination count cannot be zero. The resulting [144 local cases](rule.json) cover both commands. Synthetic addresses realize these cases at a focal cell. The graph fills an empty cell exactly when its incoming count is one, leaves an obstacle unchanged, and vacates a grain exactly when its destination is empty and receives one proposal.

If both inferred route tables are correct, these inputs agree with the simulator at every cell of any valid starting board. The local check then gives equality of the whole next board. Reapplying that argument proves equality at every finite horizon under any sequence of the two commands, provided the routes and rules stay fixed. This conditional statement concerns this simulator. The scored trajectories and eight-command tables remain separate empirical tests.
