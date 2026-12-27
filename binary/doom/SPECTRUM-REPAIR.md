# A single measured steering decision in Hangar

**Uses contextual equivalence for an intervention at decision 448 (zero based).**
The other moves come from the old private 538-decision champion. That route
was obtained by search. Its exits cannot be credited to this learner.
The question here is whether sharing evidence between sensor histories
changes the steering choice and improves the exit rate on fresh starts.

## Run on the owner's machine

Use the existing ViZDoom 1.3.3, NumPy and OpenAL Soft setup with Python 3.11+
and the same local Doom shareware 1.9 IWAD and second-leg champion JSON as
145. Keep the output directory, plan and game files private. From the repo
root, with those paths set in the environment, run

```sh
python -B -m unittest binary.doom.spectrum_tests binary.doom.test_selfplay binary.doom.test_route
python -B -m binary.doom.spectrum_hangar --iwad "$DOOM_WAD" --plan "$HANGAR_CHAMPION" \
  --out "$HOME/hangar-spectrum" --workers 4 --seconds 7200
```

Use a new output directory. The first command checks contracts only. The
second schedules 1,472 real games locally with a two-hour default deadline.
The test split is fixed. Repeating the command reuses the same starts.

## What gets learned

1. Play each skill-2 E1M1 start three times. Keep the original button set
   or substitute one of two distinct strafe settings for four tics. Try
   left, right, then neutral, skipping any duplicate of the original. All
   other controls remain fixed. Require identical pre-action hashes of
   sampled RGB, stereo, timing and preceding controls. Earlier endings
   supply no label for an action that was never executed.
2. Use the last three pre-action checkpoints, spaced 16 decisions apart.
   A fixed encoder reads current brightness asymmetry and stereo balance,
   one-interval brightness and balance changes, and two-interval brightness
   and audio-level changes. Fit six lower-median thresholds on the first
   96 starts only. Each resulting six-bit history is a candidate context.
   The encoder itself is hand-designed and can alias distinct places.
3. For each action, record the reduced integer ratio of failures to clean
   exits by decision 538. Two contexts may share calibration evidence only
   when these rows match for **every** action and each context appeared at
   least twice. Rebuild after a second 96 starts. Record a separating action
   for pairs that split, and for distinguishable pasts with the same present
   bits. These are finite empirical comparisons with limited samples.
4. Pick the best training exit fraction by cross multiplication. Ties favor
   keeping the route when it is among the best. On 128 separate calibration
   starts, require at least two matched checks in the frozen class, more
   rescues than losses, and no net loss in that specific context. Otherwise
   keep the supplied route. Unseen and sparse contexts also abstain.
5. On 128 held-out starts, execute the frozen policy live and all three
   fixed options. The actual controls and trajectory digest must match the
   selected arm. This allows an exact comparison to four frozen controls
   on these same starts without exposing any outcomes to the player.
   Early endings remain in the test denominator.

## Interpreting the audit

In `summary.json`, check `complete`, then `test.scores.raw.grouped_changed`
and the paired `grouped_gained` and `grouped_lost` fields. The raw control
uses identical cues and evidence but keeps calibration separate per history.
Zero changed choices means no observed contribution from sharing, regardless
of total exits or merged keys. Compare against the unchanged champion,
one blind context, vision alone and the two current cues alone. Inspect
`test.reasons` for abstentions. A gain on this task covers only this
intervention and start distribution.

Local `fit.json` stores the pre-test rows, menu, plan digest, learned
decisions, witnesses and audit. `audit.json` gives each held-out decision
and the actual matched outcomes. Training, class comparisons and action
selection use integers. The engine and wall clock are external. Separately,
the legacy self-play proposal draws and route motion threshold now use
integer comparisons. Those maintenance edits do not change the attribution
of historical results.
