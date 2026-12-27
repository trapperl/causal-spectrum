# Chess choices from measured action effects

**The project's weighted contextual equivalence rule changed 1,206 of 4,515 choices. Human move agreement fell by 29.** The grouped player gained 180 matches and lost 209 against the same player with addresses kept separate. It did better on 19 games, worse on 28 and tied on 17. The metric measures agreement with the next recorded move. It cannot establish playing strength.

[Player](chess_spectrum.py) · [Shared integer rule](effect_rows.py) · [Rules helper](chess_spectrum_referee.cpp) · [Tests](test_chess_spectrum.py) · [Measured results](../results/spectrum/repair-chess/report.json)

## What learned

These are 256 previously published [Rail games](../results/spectrum/rail/games.json). Their order fixes three disjoint sets of game IDs. Training and testing are separate for this player. These games had already been used elsewhere in the project. A game split can repeat openings and does not exclude the same human from playing in more than one split.

1. **Discover move classes on games 1–96.** At each recorded position the [referee](chess_spectrum_referee.cpp) enumerates all legal moves and tries each on a copy. An address consists of the coordinate move including promotion, the moving token and the removed token. Ranks are reflected for Black. Two observed questions about the action are supplied. Which tokens moved, disappeared and arrived? Does the move give check, can a legal reply remove the moved token, is any reply legal, and did this move land on the last destination? The second question records those four bits jointly. A reply is a legal possibility. The future human move is withheld.
2. **Apply the [weighted substitution criterion](../docs/context.md).** For each address and question, divide all outcome counts by their greatest common divisor. Share one ID exactly when the two normalized rows match on both questions. The first outcome is constant within each address, checked during fitting. This also preserves the joint measured distribution on the two questions. The 5,561 observed addresses became 2,516 classes. The reply question distinguished the most ordered pairs of class representatives. These are equalities in the discovery data only. A single observation can create a match.
3. **Learn which moves people selected on games 97–192.** For each legal alternative record how often it was offered and selected, keyed by the learned class and current four-bit response. An unknown address keeps a separate identity. This is the step at which transfer could help or harm. Equal measured effects do not imply equal human preferences. The player keeps no material values or hand-weighted evaluator.
4. **Pick a legal move.** For the current response, let the overall selected and offered counts give a prior fraction $p/q=(selected+1)/(offered+2)$. A cell selected $y$ times in $n$ offers scores $(yq+8p)/((n+8)q)$. The strength of eight and the response vocabulary are supplied. Compare scores by exact integer cross products. Ties take the smallest packed move. No search beyond the supplied reply queries. No floating-point learning, gradients or backpropagation.
5. **Test on games 193–256 with the tables frozen.** Give the referee only the played prefix each time. Keep offering the actual next position from the game even after a disagreement. The reported run saved and reloaded the grouped player before evaluation.

| Choice rule | All 4,515 positions | 4,200 positions with a board key absent from both fitting sets |
|---|---:|---:|
| Learned effect classes | 1,188 | 1,058 |
| Separate addresses | 1,217 | 1,086 |
| Same class sizes with addresses reassigned | 1,157 | 1,026 |
| Response prior alone | 821 | 800 |

Class sharing reduced the choice table from 10,972 to 7,705 populated cells. This excludes the address dictionary and gives no total memory comparison. The selected move used evidence from other addresses in 1,047 positions. The alternatives can also change rank, so choice changes can exceed this count. In game `t6pEyh1T` at zero-based ply 13, the player chose the recorded `e8e7` instead of `g7g6`. The winning cell drew on 16,461 offers across its class and 1,240 for that address alone. The [report](../results/spectrum/repair-chess/report.json) includes the first three differences outside the fitting board keys. Board membership uses the referee's 64-bit key, with the usual chance of collisions.

The supplied referee reuses only the movement and legality section of [the earlier program](https://github.com/trapperl/causal-spectrum/blob/077e2c53c609987e965bafd14559407ab47f567d/binary/chess_practice.cpp). No original feature weights, evaluation function, search, engine annotations, ratings or Stockfish game records entered the learner. This is an integer chess component with a shared mathematical rule. No learned transfer to a different skill has been established.

## Reproduce or play a move

From the repository root with Python 3.12 and a C++17 compiler, build the referee and learn the reusable player locally.

~~~sh
g++ -std=c++17 -O2 binary/chess_spectrum_referee.cpp -o binary/chess_spectrum_referee
python3 -B -m unittest discover -s binary -p test_chess_spectrum.py
python3 -B binary/chess_spectrum.py train --save /tmp/spectrum-player.json
python3 -B binary/chess_spectrum.py play /tmp/spectrum-player.json
python3 -B binary/chess_spectrum.py play /tmp/spectrum-player.json e2e4 e7e5
~~~

The saved player chose `e2e4` from the start and `g1f3` after the two given moves. The tests include a starting-position legal move count of 197,281 at depth four, mate, en passant, promotion encoding, independence from the current human target during discovery and a small case where transferring through a class changes the move.

An optional match accepts the path to an installed Stockfish executable.

~~~sh
python3 -B binary/chess_spectrum.py match /tmp/spectrum-player.json /path/to/stockfish
~~~

That path was unavailable in the development environment. No Stockfish result is claimed. The match asks for 50 ms per engine move, one thread and one game per color, with simplified draw adjudication and a 240-ply cap. The cap is recorded as unfinished. Two games could establish interoperability only.
