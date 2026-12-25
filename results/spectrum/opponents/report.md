# Remembering how to beat a returning defender

[Run the lab and inspect the math](../../../binary/OPPONENTS.md) · [Roadmap](../../../ROADMAP.md#the-next-build-in-order) · [Frozen protocol](protocol.md) · [Scores](scores.json) · [First trained checkpoint](trained.json)

**White recognized all 36 changes across six runs with three consistent scripts.** It took a median of five games to commit to the right memory, with a range of three to fourteen. There were no extra switches. Each player ended with exactly three memories. On the last return to A after restart, all 307 old wins came back. The other five positions remained unsolved. Occasional random replies produced duplicate memories and missed switches.

## What the comparison measures

A king and rook try to mate a lone king within 14 White moves. White begins with the exact 751 winning positions stored by the [earlier A player](../practice/player.json). B and C are unknown. The [detector](../../../binary/opponent_model.py) compares each Black reply with its legal alternatives, tries a different strategy provisionally and uses an integer cumulative sum to decide when to switch or add a memory. We supplied the features, including the tie-break index, and the thresholds. White learned its preference counts and winning lines from games.

Each stream has 672 attempts. After 32 against A, introduce one defender for 256, bring A back for 32, introduce the other for 256, then give the first, second and original defenders 32 each. Reverse the roles of B and C in half the streams. Only the environment and the controls that need the labels see this schedule. Each method has the same starts and exploration rule. Different moves can produce different paths, discarded games and training examples.

After each block, freeze learning and play the current defender from **312 reserved starts**. These are the 160 lab boards and the other 152 reserved symmetry classes. Both sets have appeared in this project. The six runs vary practice, with repeated evaluations on the same boards. They are not independent samples of new chess players.

| Method | First B | First C | B returns | C returns | A immediately | A after 32 | Mean after changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Automatic | 289.5 | 300.5 | 292.0 | 303.0 | 256.7 | 307.0 | **299.8** |
| Keep updating one table | 106.3 | 254.2 | 112.2 | 251.5 | 285.0 | 285.5 | 216.9 |
| Reset at each announced change | 287.2 | 302.2 | 228.5 | 250.8 | 178.0 | 260.3 | 264.4 |
| Told the name, separate tables | 287.2 | 302.2 | 287.8 | 303.5 | 307.0 | 307.0 | 299.1 |

Entries are mean mates out of 312. The last column averages the six post-change block ends per stream, including both returns to A. It excludes the initial A block and the extra immediate probe before the final A practice. Each test game starts from the same current checkpoint, with within-game inference allowed. The automatic and named approaches were close. Automatic won two stream comparisons, tied one and lost three. The named player won more during practice. No advantage over knowing the name is established.

| Method | Practice mates / 4,032 | Reserved attempts | Final A wins lost / gained across six runs | B and C wins lost / gained on return |
|---|---:|---:|---:|---:|
| Automatic | 2,111 | 281 | 0 / 0 | 0 / 30 |
| One table | 1,553 | 231 | 142 / 13 | 83 / 102 |
| Reset | 1,959 | 320 | 296 / 16 | 719 / 59 |
| Named | 2,140 | 258 | 0 / 0 | 8 / 20 |

Lost and gained counts compare individual boards with each defender's earlier wins in the same stream. For A the reference is the original checkpoint. For B and C it is the end of each defender's 256 games. The single table starts with A and accepts unlimited updates. Reset receives the true change time. Named gets the true script. Practice totals include exploration and count reserved attempts against the budget. Automatic used its general rules for at least one move after a contradiction in 182 attempts. In 145 non-reserved games it withheld credit while uncertain.

## Was the strategy forgotten or temporarily inaccessible?

Before practice, a blank table wins 178, 115 and 162 against A, B and C. Forcing A's table gives 307, 55 and 231. A's skill can actively hurt against B. When the automatic player reloads before the final return to A, forcing the saved A table still replays every line exactly. A is deliberately sealed, so this integrity check alone proves little about recognition.

| Practice seed | Order after initial A | Games to commit in that order | Immediate A / 312 | Final bytes |
|---|---|---|---:|---:|
| 14930000 | B A C B C A | 4, 3, 4, 3, 9, 5 | 274 | 16,520 |
| 14940000 | C A B C B A | 9, 6, 5, 4, 5, 4 | 236 | 17,770 |
| 14950000 | B A C B C A | 3, 8, 4, 5, 5, 14 | 277 | 17,458 |
| 14960000 | C A B C B A | 5, 14, 4, 5, 6, 11 | 227 | 17,384 |
| 14970000 | B A C B C A | 5, 4, 5, 4, 8, 4 | 282 | 16,268 |
| 14980000 | C A B C B A | 7, 3, 3, 11, 4, 5 | 244 | 16,370 |

**Immediate recall is the weakness.** Before any new A practice the automatic player averages 256.7 mates, below the pooled player's 285. A separate [replay test](../../../binary/test_opponent_check.py) stopped each stream on the first commitment to A after reload. Already at that point all 312 games matched the original moves and outcomes. The player recovered by selecting the old strategy. The A table never needed retraining.

The [initial checkpoint](start.json) uses 8,030 bytes. The first final checkpoint stores 751, 377 and 402 costs in three profiles. These are compact JSON sizes, excluding working RAM. Evaluation reloads the serialized player. A second replay reproduces the first saved checkpoint byte for byte.

## When Black plays inconsistently

With probability 1/20 per non-capture we redrew Black's practice move uniformly, sometimes drawing the same reply. We kept evaluation clean. This tests recognition and training under noise. It does not measure strength against a noisy defender at test time.

- Across 36 changes, White made 31 correct commitments. In one block the right memory was already active because the prior switch was missed. Four blocks never reached the target. Four additional commitments opened duplicate memories. Seven blocks ended on the wrong slot.
- A separate stationary A test produced one false switch in 1,536 attempts. On seed 14940000's alternating run, C and B each acquired a duplicate. White missed both subsequent returns. Two memories can each appear plausible and prevent a clear choice.
- Post-change scores averaged 285.6/312. On returns to B and C, 369 earlier wins were lost and 30 gained across the six runs. All six final returns to A still replayed exactly. Final memory counts ranged from three to five.
- The evaluator credits a new slot to the current script and always expects its first slot on later returns. It counts a duplicate as wrong even if play is strong. The evaluator never supplies this mapping to the player.

The original development detector could fill all eight slots after occasional random moves. Requiring evidence across games reduced that problem. It remains possible for evidence to carry over incorrectly or an unfamiliar strategy to be mistaken for a known one. None of these tests covers humans, full chess or a continuously changing self-play opponent.

## Reproduce

The [detector and protocol were committed before scoring](https://github.com/trapperl/causal-spectrum/commit/5ec7f648e6725ee611167f6634093e448b620f65). From the repository root use Python 3.10 or newer. Node enables browser-engine and control tests.

```sh
python binary/opponent_check.py replay-opponents
python binary/opponent_summary.py replay-opponents/scores.json
python -m unittest discover -s binary -p 'test_opponent*.py'
```

The [runner](../../../binary/opponent_check.py) writes a checkpoint from the first automatic run and all scores. Each hex win mask uses bit 0 for the first lab board, bits 0–159 for the lab and bits 160–311 for the extra boards. Run the summary without an argument to inspect the checked-in results. The [32-step transformer comparison](../duel/report.md) remains separate and unchanged.
