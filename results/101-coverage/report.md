# 101 · Does the first question fix learning from a stream?

**Missed.** Forcing the model to ask about the command first gave 22 exact 128-step forecasts out of 48 on a continuous stream. The original 099 graph got 32. Both variants got all 48 right when training on separate starting boards. Seeing both commands from each particular board was unnecessary in this sample.

| Eight calibration transitions | First question | Exact rules / 24 | Exact paths / 48 | Last motion IoU | Median bytes |
|---|---|---:|---:|---:|---:|
| Consecutive | Learned | 15 | 32 | 98.55% | 154 |
| Consecutive | Command | 9 | 22 | 99.11% | 174 |
| Eight independent starts | Learned | 24 | 48 | 100% | 138 |
| Eight independent starts | Command | 24 | 48 | 100% | 90 |
| Four starts with both commands | Learned | 24 | 48 | 100% | 138 |
| Four starts with both commands | Command | 24 | 48 | 100% | 90 |

Each of 24 independent worlds drew a hidden stride with replacement. Within a world all six methods shared the same balanced commands, 32,768 cell labels per fit and two complementary paths on a fresh board. Each model was fitted separately. Every path was fixed before generating test outcomes. The command-first variant fits an independent 099 graph for each command. It gives each subtree its own depth budget. No stride or physics label is supplied.

The primary stream checks required at least 80% exact rules and exact paths, final motion IoU of 0.98, at least 5% activity and gains exceeding two paired standard errors on exact rules and paths. The observed path difference was −20.83 ± 13.43 percentage points, too uncertain to establish harm. The rule audit checks both commands and all 243 states of five relevant cells. An extra input must work under every possible assignment. Perfect local agreement is stronger than success on sampled paths.

[Scored record and fitted graphs](summary.json) · [Implementation](../../binary/scope_coverage.py) · [Prior question](../../binary/REACH.md)

Run `python binary/scope_run.py results/101-coverage --audit` from the repository root. The audit checks sources, records, local rules and decisions. It does not refit the models.
