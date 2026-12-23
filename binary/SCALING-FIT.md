# 060 · How the model learns to scale an equation

[Implementation](scaling_fit.py) · [Tests](test_scaling_fit.py) · [Source observations](scaling_data.py) · [Single-body estimator](LIVING-FIT.md)

The estimator receives a pair of measured lengths and an independently fitted equation for each source body in a family. It never sees a target trajectory, a tip mass, a friction measurement or the simulator's equation. All 174 numerator coefficients are treated the same. The shoulder torque coefficient is picked out later by the evaluator.

## Supplied assumptions

The source and target bodies in one family share hidden parameters other than length. We assume a common Fourier denominator across that family. We keep the most frequent denominator index among sources and use the median fitted factor at that index. The retained source lengths have geometric means $g_1,g_2$. Define $x=L_1/g_1$ and $y=L_2/g_2$.

We chose a model class of signed powers and sums of two powers, motivated by the [059 observations](LIVING-RESULTS.md#a-physics-check-on-the-two-recorded-examples). Development included examining the simulator and checking extrapolation on separate development families. The fitter has no table of expected powers, no feature labels and no integer rounding of exponents.

## Which terms survive?

A coefficient needs a strict majority of retained bodies with the same nonzero sign. For each surviving coefficient $w$, estimate

$$
\log |w| = b_0 + b_1 \log x + b_2 \log y.
$$

Use the least median absolute residual among fits through nonsingular triples as a robust starting point. Refit by least squares three times, retaining residuals within five times the median absolute residual, with a floor of $10^{-8}$. Reject a candidate if fewer than five observations remain, the design loses rank or an exponent exceeds 12 in magnitude. The amplitude is the majority sign times $\exp b_0$.

## When does a sum help?

For the comparison, allow residuals up to the greater of 0.10 log units and five times the most recent median absolute residual. This wider cutoff keeps curvature that a single power might otherwise discard. For at least eight surviving observations and a single-power relative RMS error of at least 0.001, consider a second model

$$
w = c_1 x^{p_1} y^{q_1} + c_2 x^{p_2} y^{q_2}.
$$

Each pair $(p_i,q_i)$ can come from any fitted single power or its coordinate swap. Fit amplitudes by least squares on relative errors, omitting almost collinear pairs. Use the best sum only if its mean squared relative error is at most a tenth of the single-power error. This is a source-data selection heuristic. The first swings on separate bodies test whether it generalizes.

The affine baseline fits $d_0+d_1(x-1)+d_2(y-1)$ by ordinary least squares using the same comparison rows. Both methods use the same denominator and retain the same coefficient positions. No fitting occurs when either method receives a new pair of lengths.

## Inspecting a saved model

Each entry under `family.terms` stores the zero-based row, output channel, a list of one or two amplitude and exponent triples, and the three affine coefficients. A missing entry contributes zero. The in-memory `powers` array marks mixtures and absent positions with NaN. The exported model uses only finite values.

~~~python
import json
from pathlib import Path
from scaling_fit import Scaling

record = json.loads(Path("model.json").read_text())
family = Scaling(**record["family"])
print(family.powers[2, 0])
law = family.predict(record["evidence"]["targets"][0])
~~~

The two printed values are the exponents of the upper and lower lengths in the shoulder's direct torque coefficient. A recovered scaling rule describes variation **within one family**. Transferring that rule to different payloads and friction without any source measurements from that family would require another test.
