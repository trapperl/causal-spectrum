# 026 · Can a glider recognize old physics and act on it?

**Yes, within this simulator.** After a single four-push camera trial the model retrieved and accepted the right old equation on 918 of 1,024 returning gliders. It then steered more precisely. The best reason to keep the archive is that it can selectively restore a forgotten response. At this scale a model that keeps all eight equations active was simpler to run and slightly more accurate on returning worlds.

[Design and decision rules](ARCHIVE.md) · [4090 report](../results/026-equation-archive/report.md) · [Full scores](../results/026-equation-archive/summary.json) · [Saved model](../results/026-equation-archive/model.json) · [Interactive replay](archive-lab.html) · [Motor adapter](deploy_archive.py)

## What a remembered equation bought us

Each of 16 learners started empty, saw 256 worlds from eight motor families, and kept four active equations. Every eviction saved the compressed coefficients and a four-number signature in a separate four-entry archive. All 16 libraries covered their four early responses. A further 256 worlds per learner tested recall and control. Each test started from the same frozen state. No test result could update that state.

| After one probe on returning worlds | Archive with gate | Four active | Eight active | Cold |
|---|---:|---:|---:|---:|
| Forecasts within 0.025 pixel | 74.72% | 53.56% | 75.83% | 36.44% |
| Goal within 0.10 pixel | 97.75% | 94.92% | 98.44% | 83.30% |
| Goal within 0.025 pixel | 77.05% | 56.45% | 78.12% | 36.33% |

Against four active equations, the archive increased first-probe forecast accuracy by **21.16 ± 1.83 percentage points**, ordinary goal hits by **2.83 ± 0.67** and precise hits by **20.61 ± 2.60**. Errors are one paired standard error across 16 sequences. The controller picked one of 625 four-command paths from the first prediction and executed it in the true simulated world. Recall mattered most when small movement errors mattered.

The comparison to eight active equations passed the planned three-point margin. The gate still trailed on returning worlds by 1.12 ± 0.42 points. Across all four groups, the gate scored 49.90% and eight active scored 50.17%. The gate knows four extra signatures. It is a selective retrieval experiment, with no demonstrated memory or speed advantage at eight equations.

## Where recall failed

The nearest archived signature picked the correct old shape on all 1,024 returns. The gate declined 106. That caution costs accuracy on true returns but greatly reduces the cost of stale equations elsewhere. On the 1,024 subtly changed worlds, using the nearest archived response unconditionally caused substantial forecast losses in 589 cases. The gate reduced that to **41 after one probe** and **15 after two**. A substantial loss means at least seven lost correct predictions out of 64 compared with the active bank alone.

| Test physics | Archive use after probe one | First forecast with gate | Four active | Cold |
|---|---:|---:|---:|---:|
| Old response | 89.65% | 74.72% | 53.56% | 36.44% |
| Slightly changed response | 12.21% | 32.40% | 33.27% | 33.46% |
| Current response | 0% | 78.92% | 78.92% | 36.63% |
| Unfamiliar response | 0% | 13.56% | 13.56% | 13.56% |

Of 125 stale acceptances, 85 were withdrawn on probe two. Five new ones appeared. Average first-probe forecast accuracy on changed worlds still fell 0.88 ± 0.17 points versus four active. A correct identity can also hurt prediction. On 63 true returns the accepted equation lost at least seven forecasts relative to active. The simulated actuator uses related harmonics, so a different combination of current equations can sometimes fit more closely.

In the replay, **test 2** recalls G2 and gets 37 endpoints right versus 14 for active alone. **Test 7** accepts G4 on changed physics, drops from 30 correct to 23, then withdraws it on probe two. The goal charts show the original first-probe plan. The second trial cannot revise that movement retroactively.

## Cost and deployment

The [4090 job](../requests/026-equation-archive.md) trained on 4,096 worlds and evaluated 4,096 more. Full blocks took 7.49 seconds, or 11.22 seconds including smoke and setup. CPU fitting, updates and inference took 5.10 seconds. CUDA planning took 0.31 seconds. The rest included simulation and scoring. Peak memory was 176 MiB CUDA reserved and 852 MiB host. All 38 run tests passed, including CUDA, and 110,000 integer costs matched. A separate CPU replay reproduced all 2,880 score cells, all 118 paired summaries and every exported model value exactly.

A [follow-up CPU benchmark](benchmark_archive.py) compares reading one frozen library with and without caching the fixed Gaussian calculations. It measures prediction from displacements only. It excludes camera processing, planning, initialization and model loading. Values below are medians of twelve sweeps of the same 256 held-out worlds, run one at a time with single-threaded BLAS in the separate verification environment. [Raw timings and batch measurements](archive-results/latency.json) show variation between rounds.

| Policy | Original µs per world | Cached µs per world |
|---|---:|---:|
| Four active | 522 | 35 |
| Eight active | 1,134 | 28 |
| Four active plus archive | 1,103 | 115 |

The cached gate has extra work to rank signatures, test the residual and decode accepted functions. The small timing difference between four and eight active equations should be remeasured on the target hardware. The first learner's archive holds 20 coefficient and denominator values plus 16 signature values. Its compact JSON takes 805 bytes with IDs and field names. Active training state and inference caches are extra.

The [adapter](deploy_archive.py) accepts a trained model and either one or two camera trials. Its three policies matched their original commands across all 4,096 test worlds. Both probe prefixes gave the same gate decisions. The largest response difference across the three policies was below 6 × 10⁻¹³ pixel. This is a numerical check on the recorded worlds.

~~~python
import json
from pathlib import Path
import numpy as np
from deploy_archive import MotorAdapter

model = json.loads(Path("results/026-equation-archive/model.json").read_text())
motor = MotorAdapter(model, policy="gate")  # also "active" or "wide"

# Supply four blank exposures and five frames of a trial from rest.
# Use motor.probes[0] as the four pushes. Each image is 32 by 32.
def plan_next_move(blank, frames, target_pixels):
    y = motor.observe(blank, frames)
    result = motor.predict(y[:, None, :])
    commands = motor.steer(result["curve"], np.asarray(target_pixels))
    return commands, result["accepted"], result["candidate"]
~~~

Use a batch dimension for images and a target vector of the same batch length. The host resets the glider and command filter before the planned movement. The adapter assumes this camera geometry and a known scalar actuator filter. A real robot would require different sensing, dynamics, constraints and validation.

## Reproduce

From the repository root, use a new output path. The playback test needs Node and the CUDA test needs PyTorch on a CUDA machine.

~~~sh
export PYTHONPATH=binary OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_*archive*.py' -v
python binary/record_archive.py --all --out runs/archive.html
python binary/benchmark_archive.py
~~~

A useful next control experiment would change payload or friction on a simulated joint, randomize when conditions return, and allow the controller to request an extra observation before moving. Measure tracking error, unnecessary probes and large misses against a controller with no memory and a fully active library.
