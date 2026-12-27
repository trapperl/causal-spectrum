# When can a sentence change a move?

**The new integer learner uses empirical contextual equivalence for both action classes and phrase classes.** The old commentary was written after the choice. Nothing here changes its historical attribution. This test asks whether an instruction can change a legal choice before execution and whether the resulting description can be checked.

[Measurements and traces](../results/spectrum/repair-words/report.json) · [Phrase learner](words_spectrum.py) · [Replay and runner](words_spectrum_run.py) · [Tests](test_words_spectrum.py)

## What was measured

All games come from the [128 archived games](../results/play-and-tell/games.pgn) against Stockfish. Those are the later saved games. The earlier rating sweep was never saved. Each opening and its color reversal stay in the same split. Skip the first eight prescribed plies and use only positions where the original Causal Spectrum engine was to move.

| Games | Use |
|---|---|
| 33–80 | Discover legal action effects and hear examples from the supplied English teacher |
| 81–128 | Learn choices from 1,367 played moves and forecast the opponent's reply category |
| 1–32 | Freeze and evaluate 1,187 positions, including the 20 [published examples](../results/play-and-tell/explained-moves.json) |

The replay independently checks legal moves, notation, the recorded continuation and the legality of the old search line. All 687 listed candidates agree with the legal menus. All 100 historical fact sets match the reconstructed line and saved scores. The original teacher accepts all 100 corresponding sentences. This checks consistency only. The historical scores were taken as given.

## What the rule does

The [supplied chess referee](chess_spectrum_referee.cpp) tries each legal move on the board. Addresses with identical normalized rows for both the token edit and possible responses share preference evidence under the [integer chess player](CHESS-SPECTRUM.md). Here 3,693 addresses became 1,391 classes. The preference data are these engine games, separate from the Rail study.

The English teacher supplies phrases for observed legal moves and replies. Each whole phrase becomes a context. Ask which game, then which role (intent, action or reply), then which **joint** set of facts. Only phrases with the same reduced empirical rows for every question may substitute for each other. This gives 1, then 3, then 1,450 classes over 2,894 wordings. Ambiguous mappings abstain. One wording per fact gets a direct execution binding, chosen last alphabetically. Other taught paraphrases require the learned class to reach that binding. The reverse lookup speaks a bound description when available.

Before each decision ask **“Next I want to move my knight.”** Under this teacher that means a knight move without capture or check. Restrict the legal menu to compatible actions and apply the same preference rule. If none qualify, retain the original preference and count the refusal. Removing class sharing leaves only the literal bindings. This particular wording deliberately tests a taught paraphrase, so the literal control always declines it.

| On 1,187 held-out positions | Count |
|---|---:|
| Eligible and satisfied requests | 752 |
| Changed choices versus either unprompted or literal-only control | 600 |
| Agreement with archived move before and after request | 317 → 177 |
| Spoken descriptions matching teacher and inverse lookup | 1,118 |
| No description | 69 |

For example, in game 1 at ply 35 the request changed the pick from g2g3 to c3e2. The speaker returned “My knight goes to e2.” The report shows the two exact integer preference ratios and board effects. Its first tuple is moving, removed and arriving token. Its second marks check, legal recapture, existence of a legal reply and landing on the previous destination. The replay resumes the *recorded* line after each independent decision.

Forecasts concern the opposing piece, move type and captured token. On 1,162 archived actions with replies, sharing gave 597 forecasts and 114 exact categories. Keeping addresses separate gave 451 and 74. For the prompted player, a reply could be checked only on the 171 positions where its choice matched the archive and a reply existed. It forecast 108 and got 21 right. The teacher's phrase “probably” denotes the modal observed category, with no probability calibration. Future moves after different choices are unknown. These are observational forecasts. The causal intervention tested is changing the command on the same board.

The grammar, questions and intent filtering rule are supplied. The learner stores complete taught wordings. These measurements establish neither free-form language ability nor improved chess strength. The learner uses integers throughout, without gradients.

## Reproduce from the repository root

~~~sh
g++ -std=c++17 -O2 binary/chess_spectrum_referee.cpp -o binary/chess_spectrum_referee
python -B -m unittest discover -s binary -p test_words_spectrum.py
python -B binary/words_spectrum_run.py
python -B binary/words_spectrum_run.py --position e2e4 e7e5 --intent 'Next I want to move my knight.'
~~~

The last command fits from the archive and chooses a move on the given board. It reports both choices, the measured immediate effects, the forecast if available and the supporting count.

## Retrospective local Hangar audit

After the [single-fork run](doom/SPECTRUM-REPAIR.md), the same phrase learner can use the three actual control options. Use an exact taught phrase for that local menu. For example, if a patch is just a left strafe, run

~~~sh
python -B binary/words_spectrum_run.py --hangar "$HOME/hangar-spectrum" --intent 'Next I will sidestep left.'
~~~

This audit reuses completed matched trials. It never sends a command to a live game.
The requested patch must uniquely match a taught phrase, have an eligible history and
beat the unchanged route in the training rows. Its **own** class must have at least
two calibration starts and a positive net gain for that patch. A net loss on the
specific history vetoes it. The requested patch must also match or exceed the
active choice's training rate and both its local and pooled calibration gains.
If any check fails, the original choice stands.

The program applies these checks before looking up any held-out outcomes.
The report counts verdicts, changed options and paired gains and losses.
No local Hangar measurements or transfer between the games are claimed.
