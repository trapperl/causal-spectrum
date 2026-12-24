# 124 · Did protecting a plan for another step help?

**The new retry solved 389 of 480 goals.** It preserved all 384 original successes and recovered five misses. The earlier 122 retry solved 392 at the same board budget. With identical timing, adding the extra protection recovered one more long goal and one more short goal. The data did not establish an advantage over any required comparison.

**A separate map failure explained every incorrect endpoint forecast.** In one world the original observations were compatible with $2^{1441}$ different maps under the shared-material assumptions. A [post-score diagnostic](alignment.md) recovered the whole map with two new boards and 1,441 grains, and proved that both counts were minimal for that case. The original planner then solved all four goals there. The official experiment keeps the misses.

[Protocol](protocol.md) · [Training evidence](training.json) · [Math and usage](math.md) · [Fit](model.json) · [Scored record](summary.json) · [Replay](replay.json) · [Diagnosis](diagnosis.json)

## Fresh score

Each of 120 new worlds supplied four goals. The first search retained eight partial plans at each decision. The retry could use the completed search's score gaps, number of surviving parents and predicted final error. It promoted four previously rejected options at a chosen step. The two-step rule then kept at least one continuation of each promoted option for one more step. Every method kept the original plan on a tie in predicted endpoint error.

| Policy after a predicted miss | 8 | 16 | 24 | 32 | All 480 | Long goals | Wrong cells on long goals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original log alone | 119 | 111 | 94 | 60 | 384 | 154 | 47,626 |
| 122 ranking | 119 | 114 | 96 | 63 | **392** | **159** | **44,320** |
| 123 stopping rule | 119 | 111 | 96 | 61 | 387 | 157 | 45,718 |
| Fixed two-step schedule | 119 | 111 | 94 | 61 | 385 | 155 | 46,404 |
| Timing trained for one step | 119 | 111 | 95 | 61 | 386 | 156 | 46,078 |
| Same timing as 124, ordinary next step | 119 | 112 | 95 | 61 | 387 | 156 | 46,148 |
| 124 timing and extra protection | 119 | 113 | 95 | 62 | **389** | **157** | **45,776** |

All six retry methods paid for the same 96 misses. The new rule changed 30 final choices and cut total wrong cells from 54,154 to 50,958. The update count rose from 1,607,040 to 2,169,904 across all goals (+35.0%). For the 240 long goals the total rose from 1,368,000 to 1,915,592 (+40.0%). These are logical board updates. The benchmark shares identical computations and counts the full cost of each deployment policy.

The two families excluded from fitting supplied 80 long goals. Original log solved 49, the 122 retry solved 53 and both 123 and 124 solved 52. The new control with identical timing and ordinary continuation solved 51.

## What the extra step changed

![Matched long-goal retries with and without an extra step of protection](comparison.svg)

On the 86 long retries, the extra step changed 199 of 688 slots across all 86 decisions. **It kept the generating prefix alive once when ordinary continuation lost it, and displaced it six times when ordinary continuation kept it.** The single extra surviving prefix was lost later. The correct prefix was among the four promoted choices just seven times. In three of those cases the quota kept its sibling without keeping the correct child.

The learned intervention happened before the original loss 38 times, on the loss 12 times and after it 36 times. Once a prefix has gone, extending other parents cannot bring that same word back. A different word could still reach the goal. Here every successful long retry in the matched pair used the generating word.

The one additional long success was the **32-step goal in world 22400098**. The new method was the only retry to solve it. Both matched searches changed the same four candidates at step six. The generating prefix was already in the leading group. Both kept it through step seven, when the quota changed four other slots. Ordinary continuation lost it at step eight and finished 504 cells from the goal. Changing the competitors allowed the protected search to keep it through the end. The two other long rescues also succeeded under 122 and 123. The [case records](diagnosis.json) use the generating word only after scoring.

## Frozen decision

The budget and retention checks passed. The map and forecast checks failed in one world. None of the six gains exceeded twice its paired standard error. **Two of ten required checks passed.** The difference is measured over 120 worlds, averaging the two long indicators within each world. The five total additions include two short goals. The three long additions were concentrated in two worlds.

| 124 compared with | Gain in percentage points | Paired SE | Worlds better / tied / worse |
|---|---:|---:|---:|
| Original log | +1.25 | 0.93 | 2 / 118 / 0 |
| 122 | −0.83 | 0.83 | 1 / 116 / 3 |
| 123 | 0.00 | 0.59 | 1 / 118 / 1 |
| Fixed two-step | +0.83 | 1.02 | 2 / 117 / 1 |
| Separately trained one-step | +0.42 | 0.42 | 1 / 119 / 0 |
| Same timing, ordinary continuation | +0.42 | 0.42 | 1 / 119 / 0 |

## Why one map mattered

The original observation procedure used 3,120 boards and 2,057,965 grain placements. All 1,460 wrong links came from world 22400028, where the learner marked all 2,304 sites provisional. It knew the three directions of each command but could not match two of them across commands. The guessed links reproduced every target calibration board. All seven searches on all four goals in this world gave incorrect endpoint forecasts. The other 1,028 of 1,056 forecasts were exact.

The [separate analysis](alignment.md) found 1,440 independent binary choices and one global ambiguity. Measuring those choices plus a single distinguishing site on two striped boards identified the map. The diagnostic uses extra observations and cannot be compared directly with the frozen search budget. This is the priority for [experiment 125](../../binary/ROUTES.md#next-proposed-study--125).

## What was available to learn?

The [training set](training.json) revisits 84 earlier misses from 59 worlds, with 28 goals at 24 steps and 56 at 32. For each miss the trainer varied the intervention time from step four to step 19. That gave 1,344 matched interventions. Each used the same four new prefixes as [123](../123-outcomes/report.md). Only the selection of their children changed.

| Result of the two completions | Decisions |
|---|---:|
| Both solved the goal | 30 |
| Only the extra step solved it | 10 |
| Only the ordinary next step solved it | 9 |
| Neither solved it | 1,295 |

Protection changed 1,322 of the 1,344 survivor sets. Its net gain was one successful completion, but it changed *which* interventions worked. Among the 84 goals, 23 had at least one successful intervention under ordinary continuation. With the extra step, those same 23 and three others had a successful intervention. These are opportunities identified in hindsight. The planner must choose one time before seeing what the retry will do.

The [timing model](../../binary/trace124.py) uses the first search's ranking gaps, the number of distinct parents still represented and the predicted final error. It compares the rewards of different intervention times **on the same goal**, which removes differences in initial difficulty. The [math guide](math.md) explains the integer fit, the shortcut for accumulating all 10,080 paired comparisons, and why the extra step minimizes local loss under the four parent constraints.

In held-world development checks, leaving out each entire world before retraining gave seven exact rescues for learned timing with protection, six for the same timing without protection and ten for the fixed two-step rule. The [pilot](pilot.json) preserved all 36 original successes and added one 16-step goal. All policies reached 13/24 long goals. We [froze the protocol](https://github.com/trapperl/causal-spectrum/commit/75a66c30bc4545dac8e052311274fca0ddf6b48a) without retuning on the fresh worlds.

## What stayed available?

The [historical audit](legacy.json) replayed all 480 archived tasks from experiment 123 with the new module attached. The 395 original successes ended after the first search. On the 85 remaining tasks the audit exercised each prior retry. All 650 executed searches matched the recorded rankings, selected words, forecasts, simulator outcomes and costs. The earlier 122 and 123 policies still reached 403 and 399 goals, respectively. This replay exercised the old skills. It does not measure the performance of the new policy on those old tasks.

The [fresh replay](replay.json) verified all 1,056 executed forecasts against their inferred routes and checked the resulting simulator errors. It verified all 144 local cases of the frozen graph. All 240 complementary paths were identical before and after attachment, of which 238 were exact. On separate eight-step tasks, previous 122 and 123 decisions and the detached log search matched in all 120 worlds. The new forced retry solved 119/120. In the ambiguous world the predicted errors favored log 784 to 804, so the protected interface kept the correct log result. A wrong map can make the strict forecast check unreliable.

## Cost and reproducibility

The first search adds a packed trace of 21 to 93 bytes depending on horizon. A decoded 32-step trace occupies about 4.3 KB when charging each integer reference separately. The two fitted timing vectors would take 64 bytes packed. The [precision audit](precision.json) confirmed the same choices with unrounded rational coefficients on all 84 training and 96 fresh retry cases for both fits. The rounding bounds certified all these choices. The trace itself was quantized, with 140 of 9,120 samples at the cap. Projections and log losses still use floating point.

Rebuilding the training comparisons and refitting reproduced the saved bytes. The full run independently regenerated the score, and the [replay](../../binary/replay124.py) checked the saved ranks, intervention times, protected children, endpoints, selections and costs. The measured scoring pass took 431.79 seconds wall time and 848.36 seconds CPU time across four threads, with peak host memory of 61,530,112 bytes. Training replication overlapped. These timings cover all arms together. Python 3.12.16, NumPy 2.3.5 and the existing Linux CPU kernel were used.

[Reproduction commands and handoff](../../binary/ROUTES.md#reproduce-and-verify)
