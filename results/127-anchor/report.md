# 127 · One repeated site reveals the pairing

**Passed.** A learner that could not distinguish two command pairings in [125](../125-witness/report.md) can now design a measurement that separates them. Two extra boards sufficed on **31 of 32** fresh primary layouts. On the remaining layout the model established that two could not guarantee recovery at the minimum placement count. A third board with a single grain finished the job.

[Protocol](protocol.md) · [Frozen code and pilot](https://github.com/trapperl/causal-spectrum/commit/d1beca9271073b223774d40706bb3660f90ed140) · [Proof](math.md) · [Score](summary.json) · [Independent replay](replay.json)

## What the repeated measurement tells us

Each 48 × 48 layout was tested twice. The two worlds had identical calibration observations. In the second world two horizontal directions under command 1 had exchanged roles. Each free site had two possible directions under each command. The model had to identify both the direction at every site and how the two commands were related. No original observation supplied a site with a known direction in just one command.

![Two planned boards overlap only at row 10, column 15. Its command 1 grain lands three or six cells to the left, revealing the pairing.](boards.svg)

In the first layout, 1,537 independent local choices and one global pairing allowed $2^{1538}$ maps. The learner assigned 774 grains to command 0 and 764 to command 1. Only the circled site appeared on both boards. It moved five cells right under command 0 in both worlds. Under command 1 it moved six cells left in one world and three cells left in the other. That comparison identified the pairing. Every other site could then be read under just one command.

The [detector](../../binary/bridge127.py) checks the two-alignment assumptions against the measured history. The [scheduler](../../binary/schedule127.py) treats the possible destinations of each grain as the endpoints of an edge. A board is guaranteed to reveal every direction exactly when this graph has no cycle and each component contains at most one initially occupied vertex. This test accounts for grains that collide or never move. It is applied **before** either reply. An independent rank check verifies every planned reading.

The guarantee assumes complete displacement sets, a shared material partition, two distinct horizontal choices per command at the free sites, a correct frozen graph, noiseless single-step observations and reset access. For F free sites the minimum cost is F+1 grain placements. All board minimality statements below concern guaranteed identification at this placement count with preplanned boards of free origins. A search cutoff alone cannot prove impossibility.

## Fresh paired evaluation

There were 32 primary layouts and 16 deliberately hard controls. Each layout contributes one independent comparison, averaging both command pairings first. The two pairings use the same locked probes. Each of the resulting 96 worlds has 4,608 links, two complementary 32-step paths and one reachable 16-step goal.

### Primary layouts

| Follow-up procedure | Extra boards | Extra grains | Exact maps of 64 | Wrong links of 294,912 | Exact paths of 128 | Log goals of 64 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen 125 | 0 | 0 | 0 | 99,075 | 0 | 0 |
| Shuffled placements | 130 | 98,826 | 0 | 21,744 | 0 | 10 |
| Always three boards | 192 | 98,826 | 64 | 0 | 128 | 62 |
| Designed | 130 | 98,826 | 64 | 0 | 128 | 62 |

The designed procedure saved **62 of 192 follow-up boards (32.3%)** relative to always using three. Both recovered the same maps and goals. They spent the same number of grains. The shuffled arm also matched the designed arm on commands, panel sizes, origins, anchor location and decoder. All primary arms shared 1,536 calibration boards and 1,097,692 calibration grains across the 64 evaluations.

The two-board fraction was 96.875% with a standard error across layouts of 3.125 percentage points. Subtracting two standard errors gives 90.625%, above the predeclared 50% threshold. The log goal gain over shuffling was 81.25 percentage points with a standard error of 5.38 points. Against frozen 125 it was 96.875 points with a standard error of 2.17 points. The exact path gain was 100 points against each. These are descriptive comparisons using the frozen thresholds.

### Why 17 layouts needed a third board

| Family | Independent layouts | Two boards | Three boards | Exact paths | Log goals |
|---|---:|---:|---:|---:|---:|
| Primary blind | 32 | 31 | 1 | 128/128 | 62/64 |
| Saturated rows | 8 | 0 | 8 | 32/32 | 16/16 |
| Obstructed row | 8 | 0 | 8 | 32/32 | 15/16 |
| All | 48 | 31 | 17 | 192/192 | 93/96 |

* In the eight saturated controls each row had either 48 free sites or none. At most 24 placements per board fit in a universally readable row. There was no room to repeat a site.
* In the eight obstructed controls and in primary layout 22700018 a full row could not be divided between the two commands even without an anchor. In 22700018 the choices were (+1, +3) and (−2, +2) in row 3. A separate search over forbidden paths and cycles confirmed the obstruction.
* In all 17 cases two stripe boards read every local choice under command 0. An isolated grain under command 1 revealed the pairing. All three boards were specified in advance. Across all 48 layouts the largest search used 5,051 of the 50,000 allowed nodes. No cutoff was mistaken for a proof.

The [exhaustive catalogue](catalog.json) covers all 66 × 66 ordered combinations of two nonzero horizontal offsets from −6 through +6 per command. On a **single fully free row without an anchor**, 4,100 combinations admit a readable 24/24 partition and 256 do not. Short periodic masks through period 12 covered 3,881. The [independent search](../../binary/catalog127.py) used the fact that at saturation every empty site must have a possible sender. It rejected short cycles and occupied paths with blocked endpoints, then checked surviving complete partitions against the graph criterion. The catalogue alone cannot establish feasibility on a whole layout. The anchor still has to fit elsewhere.

## What changed for planning

All 442,368 links were right in the 96 designed evaluations. All 192 self-fed paths were exact. The four protected planning choices made zero endpoint forecast errors. The original log planner reached 93 goals, 122 reached 95, 123 reached 93 and 124 reached 94. All used their existing ranking parameters. The shuffled log result was 11/96. No arm falsely certified a link. The designed strategy spent 226 additional boards and 148,510 grains over 2,304 calibration boards and 1,646,926 calibration grains.

### Why the last goal was missed

In the original pairing of 22700018 every scored policy missed the goal. The map was correct. The log search discarded the generating prefix at step five when it ranked 12th among 16 candidates. The predictor correctly anticipated that the chosen word would miss 526 cells. The other two log misses dropped the generating prefix at step four in positions 11 and 9.

After scoring, we [traced the misses](../../binary/misses127.py) and tried a wider search. Widths 16 and 32 recovered all three misses. We then compared widths 8 and 16 on the full set. [Width 16 reached 96/96](misses.json) with no losses, at 2,908 board updates per goal instead of 1,660, a 75.2% increase. The comparison uses the same inferred maps, goals and ranking. Width 16 was chosen after seeing failures. It needs fresh confirmation and does not change the original scores.

## Retaining previous skills

A [historical rerun](legacy.json) reconstructed all 60 earlier 125 cases. In the 12 blind cases this method spent 24 boards and 18,183 placements. It recovered all 55,296 links and 24 paths. Log gained 11 goals and 122 gained 12. The other 48 cases retained the previous routes, uncertainty, observations and all four planner decisions. Across those 60 worlds, exact maps would rise from 36 to 48 and exact paths from 72 to 96. The original scores remain unchanged. The 12 mixed-pair cases still lie outside the construction.

The [combined interface](../../binary/observe127.py) accepts the existing safe baseline, uncertainty mask and calibrated views. It keeps 125's witness when available, tries 127 on eligible blind cases and otherwise leaves the previous result untouched. No new weights were fitted. This CPU experiment used the 110 graph and did not use experiment 126's training streams, results or GPU.

~~~python
import observe127

query = observe127.prepare(graph, views, offsets, pins)
# Inspect query.panels and query.proof before requesting any response.
routes, pending_links, details = query.resolve(baseline, pending, observe)
~~~

## Verification

The [pilot](pilot.json) and the fresh study passed. A complete CPU rerun reproduced the result. The [separate replay](../../binary/replay127.py) reused the placement generator, then reconstructed all 288 purchased maps and their uncertainty from connected flips. It checked 768 path evaluations, 1,536 selected words and seven paired statistics. The graph theorem also matched exhaustive observation tests on 179,604 single-board assignments and 468,300 joint maps. The first scoring pass took 43.7 seconds of wall time with four workers here, excluding replay.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_*127.py'
python binary/scope_run.py results/127-anchor --pilot --audit
python binary/scope_run.py results/127-anchor --audit
python binary/theorem127.py
python binary/catalog127.py | cmp - results/127-anchor/catalog.json
python binary/legacy127.py | cmp - results/127-anchor/legacy.json
python binary/replay127.py --pilot
python binary/replay127.py | cmp - results/127-anchor/replay.json
python binary/misses127.py | cmp - results/127-anchor/misses.json
python binary/plot127.py | cmp - results/127-anchor/boards.svg
~~~
