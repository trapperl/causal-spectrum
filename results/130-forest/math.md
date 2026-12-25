# 130 · The placement proof and the integer model

[Protocol](protocol.md) · [Optimizer](../../binary/forest130.py) · [Probe reader](../../binary/read130.py) · [Direction tables](../../binary/table130.py)

## A four-state test for a cyclic line

Place exactly six grains on the ring of 24 sites. At each occupied site i the two possible destinations are i−1 and i+1, with indices taken modulo 24. Connect those destinations by an undirected edge and mark the initially occupied vertices. The [127 theorem](../127-anchor/math.md) says all direction assignments are distinguishable precisely when the graph is a forest with at most one mark per component.

Before any sites are selected, all possible edges form two disjoint cycles of length twelve. Six edges cannot close a cycle. It remains to exclude two marks on one path.

Read the distances between consecutive origins cyclically. A distance of one creates a pair of adjacent grains. Each marks a possible destination of the other. A sequence of distances of two continues a path through a shared landing. A second distance of one, before any distance of three or more, marks that path again. The shortest violation is three consecutive grains. Conversely, a path joining two marks contains a subpath between consecutive marks. Its origins are spaced by two. Any occupied site between these origins would be an intervening mark. At the two ends the marked destinations are adjacent to the outer origins. Thus the forbidden pattern is **a gap of one, zero or more gaps of two, then a gap of one**. At least one gap is three or larger because the six gaps sum to 24.

Use the following transitions. A one places a grain. A zero leaves a site empty.

| State just before this site | Read zero | Read one |
|---|---|---|
| 0 · Clear to begin a chain | 0 | 1 |
| 1 · Previous origin has no left mark | 0 | 2 |
| 2 · Last origin belongs to a chain marked on the left | 3 | Forbidden |
| 3 · One blank follows that marked chain | 0 | 2 |

The first adjacent pair takes state 1 to state 2. Extending a marked chain by a gap of two takes 2 to 3 to 2. Two blank cells in a row always reset to state 0. Requiring identical start and end states handles the seam. Removing states 2 and 3 gives the separated control.

For each of four possible start states, keep the best cumulative weight for every current state and number of placed grains through the first j sites. Extend each feasible partial solution by zero or one according to the table. A one is allowed only on a previously unmeasured site. The future depends only on the remaining sites, current state, count and start state, so retaining the maximum at each entry is exact. Take the best closed walk with six grains. Add the 24 independent line optima and choose the better command. This maximizes **summed local utility under this budget**. The data decide whether it also improves forecasts.

![Worked placements and paths](line.svg)

## Reading a blocked landing

Write x for the initial occupancy, y for the reply and p for the positive-direction indicator at each occupied origin, zero elsewhere. There are at most two possible senders per site. At an initially empty landing, output one means exactly one proposal, which equals the exclusive or of the proposals. For an occupied i the two candidate equations are

$$
p_i = 1 \oplus y_{i-1} \oplus p_{i-2}
\quad (x_{i-1}=0),
\qquad
p_i = y_{i+1} \oplus x_{i+2} \oplus p_{i+2}
\quad (x_{i+1}=0).
$$

A mark disables the equation at that landing. At least one end of each path is empty, giving a starting value. Propagate from either end for six parallel passes. The reader replays both arrivals and departures to reject impossible replies. A vertical board uses the same procedure on transposed coordinates.

The [independent enumeration](../../binary/test_read130.py) compares all 134,596 six-subsets with 127's graph criterion. It forms explicit proposal counts for all 64 assignments on each of the 103,816 legal patterns. All **6,644,224** assignments were decoded correctly. The [optimizer tests](../../binary/test_forest130.py) also check forced eligibility on every pattern and compare weighted optima with enumeration on smaller eligible subsets.

## A small learned model

A direction has three possible evidence states at each neighboring site. Encode unknown, negative and positive by digits 0, 1 and 2. Read the eight surrounding positions in row-major order, skipping the center, with the first digit least significant. Map each of the 3⁸ codes to its smallest code under rotations and reflections of the square. The sorted distinct representatives define 954 class indices.

Each training example contributes one integer count for its true bit at an unknown center. For each class, pool positive counts with negative counts of its sign-reversed class, and vice versa. This is a symmetry assumption. Self-reversed classes give equal scores. Add one count per outcome. Store the positive fraction multiplied by 4,096, rounded to nearest with even ties and clipped to [1, 4,095].

Store three rows for horizontal direction A, vertical direction B and D = A XOR B. [model.u16](model.u16) is a row-major array of little-endian unsigned 16-bit scores, with no header. This is 3 × 954 × 2 = **5,724 learned bytes**. Computing the class index, retaining the observations, the search program and the 110 graph all take additional storage.

At inference, known bits are clamped to their exact endpoint scores. An observed pairing requires both directions. Apply the [unanimity rule](protocol.md) before combining fields. For each possible assignment a,b, multiply the scores of A = a, B = b and D = a XOR b, using the complement to 4,096 for zero. Sum the compatible weights for each direction and divide by the total to obtain its marginal score. This uses the algebraic relation while allowing the local pairing to vary. Correlated evidence means these scores need not be calibrated probabilities. No guessed pairing or inferred direction is counted as a certified observation.

## Integer limits

* The signed ternary code fits in 16 bits. Each training field has at most 8,192 × 576 = 4,718,592 examples. Counts, smoothing and rescaling use signed 64-bit integers.
* With Q = 4,096, the four masses sum to at most Q³. A scaled numerator is at most Q⁴ = 2⁴⁸. Division uses quotient and remainder with even ties. The integer uncertainty floor(q(Q−q)/1,024) is at most 4,096. The product is widened before multiplication.
* The optimizer stores the primary line score times 2²⁷, minus 2²⁴ for each adjacent pair, plus a 24-bit mask with the lowest coordinate most significant. The low-order terms cannot outweigh a one-unit score difference. A parity tie is resolved separately. Even the solver's allowed ceiling of 100 million per origin leaves packed magnitudes below 2⁵⁷. Invalid walks begin at −2⁶¹ and stay below −2⁶⁰ after six maximum credits.
* Decisions use Python integers. Fitting, placement, decoding and forecast execution use integer or Boolean operations. The synthetic generator uses floating point for its spatial fields. Timing, reported means and standard errors use floating point too. This is an integer learner inside a mixed-arithmetic experiment.

Load the model from the repository root in Python with `PYTHONPATH=binary`.

~~~python
from pathlib import Path
import run130, study130

table = run130.load(Path("results/130-forest/model.u16"))
e = study130.episode("stress", 100, batch=1)
known, positive = study130.calibration(e)
plans = study130.questions(known, positive, table)
j = study130.PLANS.index("forest")
print(int(plans.commands[0, j]), int(plans.boards[0, j].sum()))
~~~
