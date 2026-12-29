# World Model V1

**Work in progress.** [Design](../../desk/world-model-v1.md) · [Independent checks](../v1_audit/README.md)

One program, one learned kind of rule and one saved file. The pendulum is working. Pictures, chess, navigation and words come next, in the same engine and file.

## What works now

A double pendulum with a motor at each joint. The model sees where two lights are, hears two microphones and chooses a pulse five times per simulated second. Nobody gives it an equation, an angle, the motor strength or an expert to copy. Development results on 128 paired new starts, 100 looks each:

| Condition | Average height, 2 is straight up | Stayed up throughout |
|---|---:|---:|
| Model | 1.97 | 127/128 |
| Motors weak | 1.88 | 117/128 |
| Motors weaken and recover, unannounced | 1.97 | 127/128 |
| Lights off for 30 looks, sound on | 1.91 | 117/128 |
| Lights off for 30 looks, sound off | 1.35 | 23/128 |
| Left and right swapped in its forecasts | −1.03 | 0/128 |
| Random pulses | −0.14 | 0/128 |
| No pulses | −0.15 | 0/128 |

These are development numbers. The arm, the goal signal and the planning settings were adjusted along the way on other starts. This is not a frozen, scored run.

## Where the owner's mathematics does the work

- **Discovering the hidden motor strength.** Two recordings are alike when the same situations lead to the same outcomes in both. One pass of the [shared-context operator](../../docs/context.md), with what ordinary forecasts already explain subtracted, sorts 60,000 unlabeled practice episodes into two kinds. **99.8% match the real motor setting.** On a smaller early version, repeated guess-and-refit from random starts stayed at chance, about 50%, while the operator reached 88%.
- **Evidence counts and backoff.** Every forecast is $(n+8b)/(N+8)$ down a path of learned tests.
- **The exact swap rule** is implemented and passes the independent checks. It has not been applied to the pendulum yet, so it earns no credit there.

## What is supplied

The simulated arm, camera and microphones. Four position measurements, the center of the light in each of two color planes. Loudness and pitch per ear. The goal signal, how far the lights are from standing straight up. Two hidden kinds are assumed. The planner looks six pulses ahead with 32 sampled futures and 256 candidate histories, more than the 32 histories in the design. Physics uses ordinary decimals. Learning, forecasting and choosing use integers only.

The arm moves in light gravity and was slowed until the camera could resolve a pulse. A heavier, faster arm fell much more often.

## Run it

~~~sh
mkdir -p runs/v1
g++ -std=c++17 -O3 -march=native binary/v1/v1.cpp -o runs/v1/v1 -pthread
runs/v1/v1 train runs/v1/model.v1          # about 40 seconds on 32 threads
runs/v1/v1 check runs/v1/model.v1 128
runs/v1/v1 watch runs/v1/model.v1 1 > runs/v1/trace.json
python3 binary/v1/viewer.py runs/v1/trace.json runs/v1/watch.html
g++ -std=c++17 -O2 binary/v1/bridge.cpp -o runs/v1/bridge
python3 -B binary/v1_audit/check.py --adapter runs/v1/bridge
~~~

All 63 of Astra's public checks pass through [the bridge](bridge.cpp), which calls the same memory, loans, evidence sharing and swap rule.
