# What transferred between the motor and the four lamps?

**The shared memory changed real command choices. Its gain came from the other machine’s ordered history.** Sharing support among equivalent empirical histories changed another 223 lamp commands and five motor commands. That second change cost six puzzles and added zero settled rigs.

[Integer learner](link_transfer.py) · [Shared response rule](effect_rows.py) · [Existing benchmark](bridge_sessions.py) · [Evaluation](link_transfer_run.py) · [Tests](test_link_transfer.py) · [Results](../results/spectrum/repair-transfer/report.json)

## What the machines share

The same fitted table serves both machines. It predicts a wiring reversal from up to eight previous measured effects. The meaning of a reversal is supplied. A motor command and its negative are paired. Lamp buttons are paired by changing the lowest bit. A reversal is inferred only when the next observation fits the opposite command better. Equal errors leave a missing label in memory. The learner never receives the true reversal tape or a fault pattern number.

For each history suffix, measure both the next symbol and the next ordered pair. Unknown target symbols supply no counts. Separate sessions never contribute a transition across their boundary. A history with both rows available can use the same class as another exactly when both empirical distributions agree after dividing counts by their greatest common divisor. The table retains counts by suffix. Missing rows cannot certify a match. Across four independent fits, 1,046 complete entries shared an already observed signature. This describes the finite evidence only.

Combining support **within each depth** is a further hypothesis. The learner begins with zero reversal probability and uses two votes from the shorter context when estimating a longer one, in integer units of 1/4096. The unpooled comparison preserves every measured rate but uses only the original suffix's support when blending. An equivalent class cannot add an observation from another depth during this step. The same observations do inform multiple levels of the hierarchy. They are not independent votes.

The motor uses the indicated command unless reversal is more likely than normal wiring. The lamps compare expected final Hamming errors for the ordinary and swapped buttons, considering a nominal second press on the first decision. Wiring is shared. Goals, measurements and clean mechanics are specific to each machine.

## What was supplied and learned separately

- The two-link rig reuses the [new integer experiment’s measured swing commands](../results/spectrum/repair-links/report.json) and rebuilds [its control policy](link_spectrum.py) from measured interventions. It receives quantized noisy joint readings here. The existing Bridge simulator supplies the torque grid, noise, disturbance and judge. There is no camera or microphone requirement in this task.
- The four lamps use [the original generator](world_experiment.py). For each button and output bit the learner searches for the smallest zero-, one- or two-bit block that completely and consistently predicts observed toggles. The candidate family is supplied. The chosen variables and truth tables are learned from 128 transitions per button. All 1,024 transitions at withheld switch settings across the four worlds were correct. Goal trials use those settings.
- Floating-point physics, sensor generation and unit conversion are external. The learner and command selector receive integers. The old fitted controller and Walsh model are unused.

## Held-out control

In each world the two machines practiced with different burst patterns. Each then faced the other machine’s pattern on fresh tapes. This makes cross-machine experience relevant by design. It does not test transfer to an arbitrary new fault. The shared learner used two 128-command sessions per machine. The equal-budget local model used four sessions on its own machine. The shuffled comparison permuted the peer’s symbols inside each session. Results cover four worlds with 64 new starts each, 260 motor commands or 32 two-press puzzles per start. Scores come from the original Bridge closed-loop judges.

| Evidence available | Settled rigs / 256 | Puzzles solved / 8,192 |
|---|---:|---:|
| Both machines, class support shared | 5 | 7,589 |
| Own first two sessions | 0 | 6,378 |
| Own four sessions | 0 | 6,324 |
| Both, other machine’s history shuffled | 0 | 6,739 |
| Both, original support per suffix | 5 | 7,595 |
| Both, only last symbol and base rate | 2 | 6,834 |
| Ignore wiring faults | 2 | 6,783 |
| Other machine only, exploratory | 37 | 7,531 |

At each live shared decision the evaluator also requested alternatives on the **same observation and history**. Against equal-budget local practice, 5,395 of 39,831 motor commands and 2,388 of 16,384 lamp commands changed. Each comparison's outcome in the table uses its own actual trajectory. Direct command changes and eventual success are distinct measurements.

Motor control under faults remains poor. After the primary comparison, two diagnostics were added. With clean wiring and no fault memory the same rig policy settled 223 starts. Using only the other machine's practice gave 37 settlements on the faulty rig. That comparison benefits from knowing which source encountered the test pattern. No automatic source selection is claimed. All results are descriptive.

With the [two-link report](../results/spectrum/repair-links/report.json) present, run from the repository root with Python 3.12 and NumPy.

~~~sh
python3 -B binary/link_transfer_run.py
python3 -B -m unittest discover -s binary -p test_link_transfer.py
~~~
