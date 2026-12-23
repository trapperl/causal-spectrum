# 061–063 · What does previous experience buy?

[060 results](SCALING-RESULTS.md) · [Runner](carry_experiment.py) · [CPU fixtures](carry-results/cpu.json) · [Outcome verification](carry_audit.py) · [Architecture and cost](CARRY-COST.md) · [Compute protocol](../COMPUTE.md)

In 060, each family supplied 17 training histories and the model knew the lengths of both rods on a new body. These three studies separate the value of prior experience, the information in a short movement and the value of choosing the next movement.

| Study | Question | What is available on a new body? | Main comparison |
|---|---|---|---|
| [061 · Transfer](CARRY-TRANSFER.md) | Do learned exponents transfer to another load and friction? | Exact rod lengths, no motion before the first launch | Two calibration bodies with and without knowledge from three previous families |
| [062 · Identification](CARRY-HIDDEN.md) | Can short responses reveal five hidden properties? | Four prescribed motor pulses and noisy movement readings | Binary retrieval against shuffled training labels and a prior, with continuous retrieval for comparison |
| [063 · Probe choice](CARRY-ACTIVE.md) | Should the next pulse depend on the previous reading? | The same pulse library, with a choice after each measurement | Adaptive actions against reassigned, fixed and random sequences |

Each study runs independently. No stage reads the results of another. Each block starts with fresh training data. In 061 the model learns across families within a block. In 062 and 063 it has a labeled library and can reset between pulses. These are separate tests of capabilities needed for a longer lived learner. All results concern simulations.

## Design and review

Each study has 16 independent scored blocks. The unit for uncertainty is the block. Subtract paired success rates within blocks, then report the mean difference and one standard error, the sample standard deviation divided by four. A gain above two standard errors supports an improvement. A loss beyond two is adverse. Otherwise classify the comparison as inconclusive. Lower overspeed is better. The linked plans specify primary criteria and any practical margins in advance. Report all comparisons, including losses. There is no adjustment for multiple comparisons.

| Study | Scored base B | Scored units per block | CPU peer block | Smoke costs | Score columns | Paired contrasts |
|---|---:|---|---:|---:|---:|---:|
| 061 | 16,000,000 | 8 targets in one new family | 8 | 1,033,360 | 116 | 104 |
| 062 | 16,100,000 | 128 new bodies | 15 | 534,288 | 60 | 44 |
| 063 | 16,200,000 | 128 new bodies | 7 | 1,124,112 | 78 | 62 |

Use B + 100j for blocks j = 0 through 15. Study 061 also uses offsets +1, +2 and +3 for each block's donors. Smoke uses B − 200 and the full-size timing block uses B − 100. CPU pilot timing and blocks use B − 600, B − 500 and B − 400. Development uses separate ranges starting at 15,000,000, 15,010,000 and 15,020,000 respectively, each of width 10,000. No scoring draws are used in development.

Fitting, simulation and intervention selection use NumPy on CPU. The shared CUDA ranker scores the 41 candidate torques in 061 and distances to the library in 062–063. Smoke compares **every integer cost** with CPU and checks a separate exact fixture. The runner uses the shared GPU lock, a 2 GiB CUDA allocator cap, 14 GiB host memory guard, 25-minute progress watchdog, atomic block checkpoints and a 90-minute budget per study from smoke. It saves partial summaries and exits on errors. Use the repository's [host protocol](../COMPUTE.md) for GPU work.

The host recomputes every aggregate and paired statistic and replays only block zero, including the exported example. A separate reviewer uses the indicated zero-based peer block with the runner's `--peer` review option. Require exact fixture digests and discrete model fields, absolute error at most 0.00001 per exported float and at most one percentage point discrepancy per sampled score. Preserve every discrepancy.

The audit reads the original checkpoints and exports outcome strings in target order. In `evidence.json` each `blocks[i].outcomes[group][method]` character records one event, with 1 for true. For speed columns a 1 represents a violation. Recounting those bits must reproduce every score. The export stores summary, model and block-list digests. With just the public files, use `carry_audit.verify_evidence(summary, model, evidence)` to check their consistency. The study runner separately verifies the aggregate statistics and sampled replay.

## Local rehearsal

Use Python 3.12 and NumPy 2.3.5. The CUDA-only unit test skips on a CPU machine. From the repository root, choose an unused directory and substitute 061, 062 or 063.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_carry*.py' -v
STUDY=063
OUT="runs/pilot-$STUDY"
for STAGE in smoke full review
do
    python binary/carry_experiment.py --study "$STUDY" --profile pilot --stage "$STAGE" --out "$OUT" || exit 1
done
~~~

The pilot runs two unscored blocks. Pilot results are solely for checking the pipeline.
