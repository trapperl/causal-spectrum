# Getting back down in 059

Between exploration, attempts and retries the simulator keeps running. For
600 ticks (12 simulated seconds), a brake uses the measured base rate v and
requests −1.5v Nm. Round the request to the nearest quarter Nm and saturate
at ±5 Nm. With perfect measurements this opposes motion at the driven joint.
Gravity, coupling and joint drag do the rest. The exact upright state would
remain stationary, so on the first tick only, apply +1 Nm if either link is
above horizontal and both measured rates have magnitude below 0.25 rad/s.

The brake sees no body labels, fitted equations or true simulator state.
The next attempt inherits all residual motion and unwrapped angles. The
reference plan starting from rest does not move the body there. Measured
readiness and overspeed should be reported separately. This fixed feedback
cannot guarantee a speed ceiling for arbitrary high-energy configurations
of the undriven joint. A numerical divergence is a failure.
