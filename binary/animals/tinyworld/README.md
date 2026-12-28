# Tiny world: does the swap rule add anything beyond direct prediction?

Exploratory test by Claude, built at the owner's request from question 6 of Astra's [review](../REVIEW.md). It was not preregistered. Claude designed the world. After one short trial of the swap-rule arm alone, Claude made it harder before any arms were compared: clue c went from 0.25 to 0.15, the readout went from 512 to 64 examples, and checkpoints moved to steps 100, 500 and 2,000. Unlike the animal models, these networks learn with gradients, because the question is whether the rule helps JEPA.

## World

Four hidden bits a, b, c and d, plus a nuisance bit n, are drawn into 48 numbers.

| Built-in difficulty | How it is drawn |
|---|---|
| Different looks, same consequences | Each observation carries one of 8 large random textures. Textures 0–5 are for training and 6–7 for testing. |
| Similar looks, different consequences | Bit c is drawn faintly, at 0.15 against noise of 0.1. |
| Misleading clue | n is drawn loudly. It equals a XOR b 90% of the time in training and 10% at test. |
| Needs two ordered actions | d is shown only after actions 2 then 3. After 3 then 2 it is inverted, and that pair is never trained. |
| Visible only jointly | Action 0 lights the lamp exactly when a XOR b. |

## Arms

All arms share the same networks, size, data and anti-collapse term.

| Arm | Training goal |
|---|---|
| JEPA | Predict the teacher embedding of the future after one query |
| Direct prediction | JEPA plus a linear prediction of all 19 trained outcomes |
| Swap rule | JEPA plus the whitened spectral objective of [the proof](../../../docs/context.md) on the same 19 outcomes |
| Shuffled swap rule | Same objective, with outcome rows permuted across histories. Rank and group sizes are kept. |

The extra losses in the direct and swap-rule arms have weight 1, and their relative strength was not tuned. Each frozen representation then gets an identical linear readout per question, trained on 64 examples from the training distribution. Each test uses 4,096 new examples. Scores are percent correct, mean ± SD over 5 seeds. Chance is 50%. Below 50% means the readout followed the misleading clue.

## Results

### Step 100

| Test | JEPA | Direct prediction | Swap rule | Shuffled swap rule |
|---|---:|---:|---:|---:|
| seen looks | 79.4 ± 2.2 | 85.3 ± 0.7 | 99.3 ± 0.7 | 90.0 ± 1.9 |
| new looks | 76.0 ± 2.2 | 83.1 ± 2.2 | 85.0 ± 2.7 | 84.3 ± 2.7 |
| nuisance reversed | 58.0 ± 1.7 | 66.0 ± 3.1 | 95.0 ± 5.5 | 68.0 ± 4.5 |
| never-trained 3-then-2 | 82.0 ± 5.4 | 97.5 ± 2.7 | 100.0 ± 0.0 | 99.6 ± 0.8 |
| a xor b, reversed nuisance | 20.3 ± 6.3 | 21.2 ± 13.9 | 82.1 ± 19.0 | 13.0 ± 4.7 |
| faint c | 51.0 ± 1.4 | 53.9 ± 1.5 | 99.3 ± 0.3 | 77.1 ± 8.3 |
| d after 2-then-3 | 82.3 ± 3.9 | 97.6 ± 2.1 | 100.0 ± 0.0 | 99.5 ± 1.1 |

### Step 500

| Test | JEPA | Direct prediction | Swap rule | Shuffled swap rule |
|---|---:|---:|---:|---:|
| seen looks | 91.0 ± 3.4 | 99.6 ± 0.4 | 99.9 ± 0.0 | 89.4 ± 2.5 |
| new looks | 77.4 ± 8.3 | 84.2 ± 3.3 | 86.3 ± 3.9 | 84.4 ± 2.0 |
| nuisance reversed | 77.1 ± 7.3 | 98.9 ± 1.2 | 99.8 ± 0.0 | 70.5 ± 4.0 |
| never-trained 3-then-2 | 75.3 ± 11.9 | 99.3 ± 1.1 | 100.0 ± 0.0 | 97.9 ± 2.2 |
| a xor b, reversed nuisance | 69.1 ± 30.3 | 100.0 ± 0.0 | 100.0 ± 0.0 | 21.1 ± 10.0 |
| faint c | 77.9 ± 7.5 | 98.4 ± 1.7 | 99.5 ± 0.1 | 74.6 ± 8.5 |
| d after 2-then-3 | 75.8 ± 12.0 | 99.5 ± 0.8 | 100.0 ± 0.0 | 98.3 ± 1.1 |

### Step 2,000

| Test | JEPA | Direct prediction | Swap rule | Shuffled swap rule |
|---|---:|---:|---:|---:|
| seen looks | 99.0 ± 1.2 | 99.9 ± 0.0 | 99.9 ± 0.0 | 97.5 ± 1.7 |
| new looks | 82.5 ± 3.3 | 84.5 ± 3.2 | 87.5 ± 1.3 | 84.6 ± 2.6 |
| nuisance reversed | 99.0 ± 1.2 | 99.9 ± 0.1 | 99.9 ± 0.1 | 92.9 ± 5.2 |
| never-trained 3-then-2 | 86.9 ± 18.4 | 100.0 ± 0.0 | 100.0 ± 0.0 | 96.8 ± 5.7 |
| a xor b, reversed nuisance | 99.8 ± 0.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 81.6 ± 14.8 |
| faint c | 99.5 ± 0.3 | 99.5 ± 0.2 | 99.6 ± 0.1 | 96.4 ± 1.7 |
| d after 2-then-3 | 87.1 ± 18.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | 96.9 ± 5.6 |

### Swap rule minus direct prediction, per seed

| Test | Seed 11 | 22 | 33 | 44 | 55 |
|---|---:|---:|---:|---:|---:|
| nuisance reversed, step 100 | +34.1 | +28.4 | +22.9 | +30.4 | +29.2 |
| a xor b, reversed nuisance, step 100 | +84.3 | +58.9 | +41.8 | +66.0 | +53.6 |
| faint c, step 100 | +44.1 | +46.5 | +43.3 | +47.5 | +45.7 |
| new looks, step 100 | +0.7 | +1.8 | +3.9 | -3.7 | +7.0 |
| nuisance reversed, step 2000 | +0.0 | +0.0 | +0.0 | -0.0 | -0.0 |
| a xor b, reversed nuisance, step 2000 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| faint c, step 2000 | +0.1 | +0.3 | +0.1 | -0.1 | -0.1 |
| new looks, step 2000 | -0.0 | +1.7 | +0.7 | +7.2 | +5.3 |

## Reading

- **Early in training**, the swap rule beat direct prediction with the same supervision on the misleading clue, the joint relation and the faint clue, in all five seeds, by 23 to 84 points.
- **By step 2,000**, both reach about 100% on these tests. In this world the rule gave speed, not a higher final score.
- **New looks** stayed near 85% for every arm. The swap rule ended ahead by 2.9 points on average, within seed variation.
- **The shuffled control** was worse than the swap rule everywhere and better than plain JEPA early on. Whitening alone may therefore account for part of the gain over JEPA, though not for the gain over the shuffled control.
- **Limits:** this is one small world of Claude's design, and loss weights were not tuned. No exact (non-spectral) grouping arm was run.

## Reproduce

`python world.py ARM 11,22,33,44,55` for each arm (`jepa`, `direct`, `spectral`, `shuffled`), with PyTorch and a CUDA GPU. Each arm writes `ARM.json`. The four arms took 5–7 minutes running at the same time.
