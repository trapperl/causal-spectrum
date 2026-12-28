# Recognizing and imagining animals from real photos

Exploratory work by Claude, requested directly by the owner. It was not preregistered. **None of these numbers is a final test:** the same 900 development photos were used throughout, including while choosing what to try next.

The goal is one gradient-free model, built on the [swap rule](../../docs/context.md), that recognizes animals and imagines new ones. The photos may be used for learning but not afterwards.

## Data

AFHQ, from the [StarGAN v2 authors](https://github.com/clovaai/stargan-v2) (CC BY-NC 4.0, non-commercial): cat, dog and wild faces, reduced to 64×64 gray.

| Set | Photos | Use |
|---|---:|---|
| Learning | 13,730 | training |
| Development | 900 (304 cat, 314 dog, 282 wild) | every score below |
| Final | 1,500 | never scored |

Always guessing the commonest name gets 314 of 900. Photos, learned memories and generated pictures are not published.

## What was built

| Program | How it works | Keeps the photos? | Arithmetic |
|---|---|---|---|
| `faces/faces.cpp` | Naming by the closest 8×8 pieces; first imagining attempt | Yes | integer |
| `faces/faces2.cpp`, `faces3.cpp` | Coarse-to-fine piece swapping; version 3 limits how much one photo can supply | Yes | integer |
| `remember/remember.cpp` | Coarse-to-fine prediction; splits a context state on evidence of different outcomes and merges states when evidence favors one shared distribution | No | integer |
| `remember/stack.py` | Spectral layers over 8×8, 16×16, 32×32 and whole-face regions; the same maps run down to imagine | No | floating point |
| `remember/names.py` | Class evidence computed in every region and passed up | No | floating point |

## Results

| Method | Named correctly, of 900 | Control |
|---|---:|---|
| Closest pieces (32×32 view) | 786 | none |
| Flat split-and-merge memory, 4.5 MB | 505 using all scales; best scale prefix 581 | not run |
| Spectral stack, 25 MB | 574 | **593** with parts mixed across animals |
| Class evidence, 8×8 regions | 708 | 354 with shuffled names |
| Class evidence, 16×16 regions | 702 | 339 |
| Class evidence, 32×32 regions | 674 | 357 |
| Class evidence, whole face | 653 | 345 |

Each control was run once. No repeated seeds or intervals were computed.

**Correction after review.** The stack control shuffles parts only to fit the projections. It then projects intact faces, and its classifier learns from intact faces. So 593 against 574 does not show that relationships between parts are unneeded. It only shows that this way of fitting projections did no better than the control. Other problems found in review: `stack.py` keeps fixed numbers of directions (some below 1) rather than only shared ones; its decoder is linear, so every generated face lies in one 220-dimensional space and blur is expected; `remember.cpp` names and imagines with different probability rules; the copy percentages in `faces2` and `faces3` are counted differently and the 20% limit is not strict; and `near.py` cannot detect copied regions.

**Imagining.** These are visual impressions, without a blind judge.

- `faces2` gave sharp faces, but it was copying: on average 94% of a picture came from one photo.
- `faces3` with a 20% limit gave plausible collages from about 69 photos each. Choosing pieces without checking fit gave static.
- The small run of `remember` gave static. The larger run's pictures were not inspected.
- `stack` gave blurry faces, many recognizable as cats or dogs. Wild faces were worst. In its control, the quarters did not match.

**Similarity to learning photos.** This is the highest correlation with any learning photo at 32×32, after removing the mean. Local copying was not tested, and blur can raise the score.

| Pictures | Average | Highest |
|---|---:|---:|
| Unseen real photos | 0.627 | not recorded |
| `faces2` | 0.966 | 1.000 |
| `faces3`, 20% limit | 0.656 | 0.842 |
| `stack` | 0.720 | 0.866 |
| `stack` control | 0.646 | 0.814 |

The stack's reconstructions explain 54% of the pixel variance of unseen photos around the mean picture (control 51%).

## Where the programs depart from the exact swap rule

- **Closest pieces** compares pixel brightness. It does not test whether contexts are equivalent.
- **Flat memory** uses Dirichlet evidence with fixed priors, randomly proposed questions, 15 residual bins and a limited search for merges. Mirrored photos are added and counted as independent evidence. Predictions average eight trees.
- **Spectral stack** works on whitened pixel covariances, not the binary pattern-by-context table in the proof. Region layout and widths are fixed by hand. Some retained eigenvalues fall below 1, and the first layer is plain principal components.
- **Kinds of face** are Gaussian clusters merged by marginal likelihood, with hand-set covariance shrinkage. Imagining samples from them.
- **Class evidence** uses a quadratic Gaussian classifier per region and sums regions as if independent. Reports passed upward are cross-fitted in two halves, but a photo and its mirror share a half. This code is not connected to imagining.

## Running it

Place the original `afhq.zip` in `afhq/`. Then:

```
cd afhq && python3 prep.py
cd ../faces && python3 cut.py
g++ -O3 -march=native -fopenmp -std=c++17 -o faces faces.cpp && ./faces name 900
g++ -O3 -march=native -fopenmp -std=c++17 -o faces3 faces3.cpp && CAP=20 ./faces3 imagine 16 1 0 c.bin
cd ../remember
g++ -O3 -march=native -fopenmp -std=c++17 -o remember remember.cpp
./remember learn m.mem 8 1500000 0 && ./remember name m.mem ../faces/dev 900
python3 stack.py learn s.npz && python3 stack.py name s.npz s.png && python3 stack.py imagine s.npz s.bin
python3 stack.py learn sx.npz scr && python3 stack.py name sx.npz sx.png
python3 names.py
python3 ../faces/sheet.py s.bin sheet.png 16 all
```

The [review questions](REVIEW.md) are open.
