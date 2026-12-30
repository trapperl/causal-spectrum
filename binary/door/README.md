# Door world: the swap rule on small action worlds

A standalone check of design [168 §8A](../../desk/168.md#a-check-the-mathematics-without-a-fitted-predictor). Two histories share a state exactly when every allowed future experiment gives the same distribution of observations.

- The learner sees only byte packets (a 4×4 grey image, eight signed audio samples, text bytes) and the legal actions. It never sees words like "click" or "open".
- It keeps a tree of observed histories with integer counts, then refines states by exact proportional row equality (gcd-reduced counts) until stable.
- An independent checker enumerates every action sequence forward and compares exact trace probabilities by cross-multiplication. It must agree with the refinement on every pair of histories, and `[h] → [he]` must be well defined.
- Integer only. No floating point, gradients or outside data. Runs in under 0.1 s.

```
g++ -std=c++17 -O2 -Wall -Wextra binary/door/door.cpp -o door && ./door
```

Exit status 0 means every expected result and every independent check held. Results: [results/door-1](../../results/door-1/report.md).
