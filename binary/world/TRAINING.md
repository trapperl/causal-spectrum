# More training, recall and the cost of interference

[Run the model](README.md) · [Math](MATH.md) · [Corpus](corpus.json) · [Integer scores](training-scores.txt)

**One model learned from 1,551,141 bytes.** Continuing the original learner on the longer mixed stream wiped out its ability to predict a whole board after a supplied move. Preserving access to learned edits recovered it. Looking up recent sequences helped most on text. Letting those lookups override everything made some actions worse even as average prediction loss fell.

## What changed

- **Keep learned rules accessible.** The earlier [combined file](../one_model.py) retained separate skills. [Experiment 122](../../results/122-retain/report.md) protected a successful first plan. Here every byte still goes through one model. A byte learned as a marker at spacing 72 also appeared in prose. The old global frequency test eventually hid the existing edit table. [Edits](edits.h) now use that test for discovery and remember locally reliable (marker, spacing) pairs for subsequent lookup. No particular byte, spacing or domain is reserved.
- **Read recent context in two ways.** Inspired by [induction heads](https://arxiv.org/abs/2209.11895), one lookup reads what followed the longest earlier matching suffix. The other estimates the local byte distribution. We tested a simple [distance preference](https://arxiv.org/abs/2108.12409) with integer votes. This is a custom discrete mechanism. No neural weights or transformer were trained.
- **Limit when the new reads may intervene.** [Recall](recall.h) compares 41 mixtures in fixed point against later outcomes. An active majority edit or a strongly selected delayed relation has priority. In those contexts the original 256 probabilities of this checkpoint survive the added layer exactly. In the final mixed test [the evaluator](evaluate.cpp) checked this identity on all 48,152 protected predictions. The rule can also protect a mistake.

On the earlier ten-game development check, the first checkpoint had 207/320 exact boards. The larger original learner got zero. With retained rules and unrestricted recall we kept 194, lost 13 and added 73. With protection we kept all 207 and added 73. The corresponding eight-action pendulum distance fell from 5,733 without protection to 4,966 with it. A separate development text and simulation stream had 73,386 bytes. We chose the protected combination before scoring the following fresh checks.

## Frozen mixed stream

The [original checkpoint](CHECKS.md) saw 104,624 bytes. We resumed once on 1,446,517 additional bytes, interleaving 638,303 text bytes from 40 project documents, 960 simulated double-pendulum starts and 96 chess sequences with their framing. There were no resets, photos, Doom data or external teachers. The core learned on CPU with integer arithmetic and no gradients. The external rig simulator uses floating point. Rounding to decimal below is reporting only.

The test has five other documents from the same project and separate simulation seeds. The subject matter, openings, prefixes and some phrases can recur. Each forecast starts from the visible history, then receives the true byte. The checkpoint stays frozen. The main row covers 52,016 literal text bytes, 44,800 sensor bytes and 33,320 board-state bytes, excluding framing and commands. Lower bits per byte is better. Top one means the highest-mass byte was correct.

| Model or read configuration | Payload bits/byte | Payload top one | Text bits/byte | Sensors bits/byte | Board bits/byte |
|---|---:|---:|---:|---:|---:|
| Original checkpoint | 3.68692 | 45.36% | 5.31760 | 4.39970 | 0.18290 |
| Original code trained longer | 2.47253 | 57.70% | 2.43211 | 4.03289 | 0.43766 |
| Retain periods, recall off (`plain`) | 2.41723 | 58.66% | 2.43530 | 4.03287 | 0.21672 |
| Flat longest match (`match`) | 2.37059 | 59.09% | 2.31785 | 4.03315 | 0.21753 |
| Distance-weighted match (`recent`) | 2.37062 | 59.09% | 2.31797 | 4.03317 | 0.21747 |
| Local frequencies (`local`) | 2.40374 | 58.66% | 2.40771 | 4.02554 | 0.21697 |
| Both, unrestricted (`unguarded`) | 2.35001 | 59.08% | 2.30449 | 4.02627 | 0.16726 |
| **Both, protected (default)** | **2.36282** | **59.10%** | **2.30454** | **4.02592** | **0.21770** |

The last six rows use the same learned checkpoint and calibration statistics. The local-only selector can still use match properties to choose its strength. Recency within tied matches showed negligible benefit. The extra reads lowered payload loss by 2.25% and text loss by 5.37% relative to `plain`. Most of the increase in text accuracy came from more training. Text top one went from 24.88% to 56.05% with more data, then to 57.04% with the complete upgrade.

Across all 135,980 bytes including tags and commands, default loss was 2.41598 bits/byte and accuracy was 58.13%. Compared with the original small model, the new one kept 56,225 correct payload bytes, lost 2,801 and gained 20,680. Mean board-byte loss worsened versus the original checkpoint. This is a single related-domain evaluation. It cannot measure general language understanding.

## Can it still act and predict whole changes?

**Chess.** We paired 100 fresh legal move sequences in ten groups. Each group starts with empty history, supplies the same move and observations to both models and interleaves text. For each move a branch predicts all 68 bytes greedily without seeing any of the new position. The next move starts from the real board. The old model had all 64 squares right on 2,272/3,200 moves. These are position predictions given commands, with no test of choosing good moves.

| Predictor | Old successes kept | Lost | Added | All 64 squares | Full 68 bytes |
|---|---:|---:|---:|---:|---:|
| Original code trained longer | 0 | 2,272 | 0 | 0 | 0 |
| Retain periods, recall off | 2,272 | 0 | 524 | 2,796 | 503 |
| Unrestricted recall | 2,161 | 111 | 509 | 2,670 | 467 |
| **Protected recall** | **2,272** | **0** | **524** | **2,796** | **491** |

The stronger criterion includes side, castling, en passant and halfmove metadata. Of 405 earlier full-state successes, the default kept 354, lost 51 and gained 137. Recall off got 12 more full states right in total. The default got 5,975/6,404 changed squares right. Across every square, unchanged included, copying the last board won 198,396 to 191,100 out of 204,800. A few poor free rollouts can damage many squares. Retention of the 64-square successes is an empirical result for these cases only.

**Pendulum.** At 64 other simulated starts the initial absolute error summed over five possible commands per start was 538 for the small checkpoint, 536 after more training, 553 with unrestricted recall and 536 with protection. With feedback over eight actions per start, total camera distance in quarter pixels was 4,402, 4,189, 4,976 and 4,189 respectively. Idle scored 10,503. This is centering one camera coordinate. The new reads preserved the larger model's score on this check. They earned no further credit for control.

## Checkpoint and replay

The supplied `Stream-Retained.csw` is 35,106,799 bytes. It includes 482,412 learned phrases, 8,192 published parts, 7,107 exact empirical roles, 20 coarse roles, 19 joint questions, 252 selected variables, 230 delayed relations and 685 candidate edits. Model storage exceeds the input size. Prediction loss excludes model cost. The 1,446,517 added examples trained the read selector. The selector and its counts take 69,848 serialized bytes in this file. Repeating training with the final protection switch produced the identical stored model because the selector scores challengers even where the output stays protected.

A 1,024-byte continuation on a disposable copy, split at byte 541 across `world` and `v1 world`, matched uninterrupted continuation byte for byte. The mixed score also reproduced after reload. The four test suites passed under GCC 14.2 with warnings treated as errors. The recall tests also passed with address and undefined-behavior sanitizers.

For this historical CSWORLD2 replay use a checkout of [832bb81](https://github.com/trapperl/causal-spectrum/commit/832bb81fb9df4fdf7e06b927752b9ddee6397456). For the current CSWORLD3 build follow [the eight-byte replay](AHEAD.md). From the repository root, with the pinned commit available in Git and a fresh output directory, the following recreates the earlier learner, both fits and the mixed scores. The producer writes a diagnostic prefix on stderr. The old learner creates the original warm start so it has no prior recall calibration.

~~~sh
set -eu
ref=9db9bb12f45b9ff7ae4c5b2f04f206a356346f1a
D="$PWD/runs/replay-retained"
mkdir -p "$D/old"
git archive "$ref" binary/world binary/context/mass.h docs/context.md docs/quantum.md | tar -x -C "$D/old"
make -C "$D/old/binary/world" OUT="$D/base"
make -C binary/world OUT="$D/bin" examples check
python3 binary/world/corpus.py "$D"
"$D/bin/experience" "$D/warm.bytes" "$D/old/docs/context.md"
"$D/bin/experience" "$D/train.bytes" "$D/train.txt" - - 960 26001
"$D/bin/experience" "$D/dev.bytes" "$D/dev.txt" - - 60 26011
"$D/bin/experience" "$D/test.bytes" "$D/test.txt" - - 100 26021
old="$D/original.csw"
long="$D/larger.csw"
new="$D/Stream-Retained.csw"
"$D/base/world" train "$old" "$D/warm.bytes"
"$D/base/world" resume "$old" "$long" "$D/train.bytes"
"$D/bin/world" resume "$old" "$new" "$D/train.bytes"
sha256sum "$D/"*.bytes "$D/"*.csw
"$D/bin/evaluate" "$old" "$D/test.bytes" mixed
"$D/bin/evaluate" "$long" "$D/test.bytes" mixed
for mode in plain match recent local unguarded both
do
    "$D/bin/evaluate" "$new" "$D/test.bytes" mixed "$mode" --compare "$old"
done
~~~

To repeat the action checks in the same shell, sum the counts over groups. The true text is reused across groups and must never be counted ten times toward the mixed test.

~~~sh
"$D/bin/check_motion" "$old" 882001 882002
for mode in larger plain unguarded both
do
    model="$new"
    how="$mode"
    if [ "$mode" = larger ]
    then
        model="$long"
        how=both
    fi
    "$D/bin/check_motion" "$model" 882001 882002 "$how"
    for i in 0 1 2 3 4 5 6 7 8 9
    do
        "$D/bin/check_stream" "$model" "$D/test.txt" "$old" "$((8851031+10*i))" "$how"
    done
done
~~~

For arbitrary files, `evaluate MODEL FILE raw` scores every byte. Use `mixed` only for files made with [experience.cpp](experience.cpp). The framing parser assigns reporting rows and validates records. It supplies no hints to the model.
