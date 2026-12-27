# The exact chess training run

[chess_practice_original.cpp](chess_practice_original.cpp) is the program that trained the reported player. It was rebuilt from the record of its edits. Compiled on the same machine, it matches the program used for training byte for byte.

~~~sh
g++ -std=c++17 -O3 -march=native -pthread chess_practice_original.cpp -o practice
mkdir -p run1 run2
./practice practice run1 900 13 2 21 &      # folder, seconds, threads, look-ahead, seed
./practice practice run2 900 13 2 22 &
~~~

The two runs trained side by side for 15 minutes from all zeros. **Run 2 is the reported player.** Training stops by the clock, so another computer will finish a different number of rounds. The changes and games in each round depend only on the seed.

**What changed later:** the current program blends the best two, three and five changes, replays the leaders for 500 games each, and confirms the winner with 1,600 games. This one had no blends or extra stage and confirmed the best survivor with 800. The newer program can also record its thoughts and list every move's score. The rules, features, search and acceptance rule did not change.

## History

[Run 1](history-1.jsonl) has 80 rounds and 542,720 games. [Run 2](history-2.jsonl) has 72 rounds and 488,448 games. One line per round:

| Field | Meaning |
|---|---|
| `games`, `seconds` | Running totals |
| `wins`, `draws`, `losses` | The challenger's confirmation match against the champion |
| `old`, `old_best` | Net score against an earlier champion, for the challenger and the champion |
| `accepted` | Whether the challenger became champion |
| `pieces` | The champion's five piece values after the round |
| `nonzero` | How many of its 30 values are not zero |

The other 25 values are left out because this project does not publish learned weights. They are kept on the owner's machine.
