# Independent player and opening check

This is a follow-up after the [matched rerun](ECHO-PROTOCOL.md). We know the matched results. Both practiced models are frozen. The [confirmation script](echo_fresh.js) checks both checkpoint hashes and the new game record digest. It has no fitting, parameter selection or search.

Use the continuation of the same pinned sample through line 123,000. Skip the game that crosses line 106,000. Exclude account names, IDs and complete move sequences from every parsed record before the cutoff, including games filtered from the original comparison. Apply the [same filters](board_data.py) and keep the first 256 eligible games with distinct accounts. This gives 512 new accounts and 17,826 moves. They are from the same sample period, so this checks generalization within that source.

From the first eight half-moves exclude every position matching the original train, development or held-out games or either player's self-play at that depth. There are 168 qualifying distinct positions. Take the first 128. Compare the two **practiced, unsearched** models against the same frozen imitation and capture opponents in both colors. Score points out of 512 and pair by opening. Play another 256 games directly and score against a one-point tie per pair. Use the original two-sided sign test with .05 threshold on non-tied opening totals. Report both tests regardless of outcome.

On all new positions compare legal top-one predictions, also reporting illegal first choices before filtering. Recheck the learned board and notation forecast, including a sampled unplayed action and eight-half-move windows. The first study's timing check stays separate. Do not use these outcomes for tuning the evaluated players.
