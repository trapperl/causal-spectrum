# Can the model follow a game when the camera goes dark?

[Watch the replay or run the observer](../../../binary/RAIL.md) · [Frozen protocol](https://github.com/trapperl/causal-spectrum/blob/5e41f574c9c533d1285ffd229e496ded529f3480/binary/RAIL-PROTOCOL.md) · [Scores](scores.json) · [Per-game evidence](trials.json) · [Roadmap](../../../ROADMAP.md#where-we-are)

**Yes, under simulated conditions.** The same practiced integer chess model, extended with a camera and sound memory, reconstructed eight consecutive moves in order in **231 of 256 games (90.2%)** before another image arrived. With muted microphones it recovered one. Each player moved four times. The observer saw no notation, action IDs, true boards or externally supplied move menus.

The human games are real. Images and contacts were simulated because the source has no audiovisual recordings. The model knows the initial position, camera orientation, chess geometry and the boundaries of each turn. One lift and one landing occupy separate parts of a short recording. A fixed three-microphone array makes those events unusually informative. This study has no real-world accuracy estimate.

## First, test the move selector

We first tested the suggestion to use [contextual equivalence](../../../docs/context.md) for choosing moves as well as predicting their consequences. The [new selector](../../../binary/RAIL-CHOICE.md) groups candidate contexts by how often the human passed, chose that move and saw a reply to the same square, saw a different reply, or ended the recording. It stored 42,110 observed addresses as 16,742 conditional distributions with exact evidence scales. A local control kept the same projections and scoring but borrowed no evidence.

| Practiced selector | Original points / 512 | Follow-up points / 512 |
|---|---:|---:|
| Existing integer tree | **364** | **351** |
| Contextual groups | 348 | 333 |
| Local counts | 342 | 334.5 |

Sharing added six points on the first suite and lost 1.5 on the second. The tree predicted more human choices in both suites. The grouped player proposed fewer illegal moves before filtering, but the local control did slightly better still. We retained the tree as the default. The [paired comparisons](choice-scores.json) support no consistent playing advantage for grouping. Exact compression preserves empirical ratios by construction. Borrowing extra support for smoothing is a separate hypothesis.

## What happened in the dark?

The [new test sample](games.json) contains 17,904 moves across 256 games from 512 different accounts. No account appeared in the earlier parsed records. Selection used the same PGN source beyond the previous cutoff, so it checks new players within the same source. Every condition started its interruption with the correct grid, castling rights and en passant target, estimated from the preceding sensor stream.

| Evidence during the gap | After 2 turns | After 4 | After 6 | After 8 | Eight recovered after next visible move |
|---|---:|---:|---:|---:|---:|
| Three microphones and original tree | 246 | 238 | 234 | **231** | 255 |
| Three microphones and grouped selector | 246 | 238 | 236 | 229 | 256 |
| Three microphones, equal move preferences | 237 | 227 | 211 | 203 | 255 |
| Two microphones | 187 | 147 | 117 | 105 | 212 |
| No lift sound | 170 | 142 | 134 | 122 | 207 |
| One unrelated knock per move | 141 | 94 | 62 | 43 | 122 |
| Microphones relocated without calibration | 131 | 72 | 53 | 33 | 84 |
| Sounds from the next game | 6 | 0 | 0 | 0 | 0 |
| Muted | 35 | 9 | 1 | 1 | 1 |

Each cell counts entire correct sequences out of 256, including any revisions made by that time. Three microphones beat muted on 230 games, lost none and tied on 26 (paired sign p < .0001). The tree and grouped model disagreed in success on just eight games, five favoring the tree and three favoring the grouped selector (p = .727). The other conditions are diagnostic.

**The ability to reconsider mattered.** In 213 games the first estimate of each hidden turn was correct. Another 18 were fully repaired before sight returned. In the first replay, the model initially places a black pawn on c6. Two turns later the sound favors a knight landing on b7. That would be impossible with Black's own pawn still there. A retained alternative with b7–b6 becomes the best explanation.

**Reconstructing the board and recovering history are different tests.** The three-microphone model had the right board in 232 games at turn eight and proposed a legal next move in 253. A legal next move can occur by chance on a wrong board. At the next visible turn, it recovered all 256 boards and their castling and en passant state, with no direct visual resets. The muted model also recovered all 256 visible boards, but needed 253 visual resets, retained the correct hidden rule state in only 185 cases and still reconstructed only one sequence.

**One pair of histories really is indistinguishable.** In game KRcNyfzw, White captured on d8 and promoted to a queen. Black captured it immediately. The tree preferred a rook, while the grouped policy happened to prefer the queen. Both were legal and led to exactly the same position. The [counterfactual check](../../../binary/rail_verify.py) replays the entire game both ways. Every available pixel and every audio sample is byte-identical. A player can prefer one story, but the observations cannot settle it. This is a concrete limit of the simulated sensors.

## Following whole games

In a separate pass a simulated hand partly covers one in four frames. The camera keeps running throughout. Scores refer to the immediate estimate at each step.

| Observer | Exact boards / 17,904 | Exact moves on 4,479 obstructed turns | Games with every move correct / 256 |
|---|---:|---:|---:|
| Per-square camera reader alone | 13,425 | — | — |
| Vision and chess history | 17,492 | 4,067 | 53 |
| Vision, audio and chess history | **17,760** | **4,335** | **146** |

The last two conditions use the same tree and the same images. Sound helped on 159 games by exact move count, hurt on one and tied on 96. Whole-game perfection remained 57.0% even with 99.2% of moves right. One error spoils a game on this metric.

## How the signals enter the model

The [camera](../../../binary/rail_camera.h) learns from 512 pictures of two known calibration layouts. It then assigns locations to sounds from visible changes. Of 8,192 image pairs from the original training split, 8,002 had two confident changes. This stage sees no human move labels. The sound memory learns lag counts for three microphone pairs at each square. On 2,048 hidden actions, picking the two most likely contact locations independently got both right 1,430 times. Geometry, predicted consequences, alternative histories and learned preferences help combine this noisy evidence.

The [tracker](../../../binary/rail.cpp) keeps 12 histories and scores the disagreement between predicted boards and observed image patches, contact lag costs and action preferences. The motion templates, original choice tree and practiced adjustment come from the untouched [Echo checkpoint](../echo/model.json). The [sensor memory](sensors.txt) adds 44,867 bytes. The [alternative policy](choice.txt) adds 478,776 bytes. All learning, memory, inference and ranking use integer arithmetic. The simulator, separate referee, playback and statistical reports are external.

The native code audit inspected 27,971 observer instructions and 16,695 selector trainer instructions. It found no floating-point or vector instructions. Menu checks covered 528,835 legal alternatives in real positions. The 528,691 supported choices matched the separate referee. The model still lacked transitions for 137 bishop promotions and seven knight capture promotions. None was actually played. Eleven additional fixtures passed. Removing every returning image and zeroing all intervention banks reproduced all 2,048 primary blackout decisions. The [replay and audit commands](../../../binary/RAIL.md#reproduce-the-controls) rebuild these checks.

Per-game entries in [trials.json](trials.json) store whole-game correct board and move counts. For each gap condition the seven integer bit masks record correct current move, grid, grid plus hidden rule state, reconstructed sequence, uninterrupted first guesses, visual reset and revised sequence. Bit zero is the first hidden action. Bit seven is the eighth. The last four bits are returning observations. The [scores](scores.json) include hashes of both packet streams and the complete traces.
