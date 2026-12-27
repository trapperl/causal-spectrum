# Learn chess by playing yourself, then say what you are doing

[Results](../results/play-and-tell/report.md) · [Player](chess_practice.cpp) · [Words](words.py) · [Example sentences](lessons.py)

Two separate learners. The chess engine tunes 30 supplied feature weights through self-play with supplied rules and search. The words learner describes recorded decisions in chess and Doom. Neither learner uses the project's exact contextual equivalence rule. The words do not choose moves. Neither uses gradients, backpropagation or a transformer, and both learn with integers. They run on a CPU.

## The chess player

**What we supply.** The rules, a list of 30 things it can notice on a board and a search that looks a few moves ahead. The list has five piece values, how far each kind of piece has advanced, how central it is, how many squares it reaches and eight patterns such as a passed pawn or an attacked king.

**What it learns.** One whole number for each of the 30. All start at zero, so at first a queen is worth nothing. The judgment of a position is the sum of each number times White's count minus Black's.

**How it learns.** Each round:

1. Make 64 copies of the champion and nudge one to three numbers in each.
2. Play each copy against the champion from random openings, once with each color. Keep the best 16, play more, then keep the best five.
3. Play the leaders again. The current version also tries blends that add up the changes of the best two, three and five.
4. The winner plays 1,600 new games that did not help choose it. With W wins and L losses, it replaces the champion only if W > L and (W − L)² > 2(W + L). It must also hold up against an earlier champion. The [original run](../results/play-and-tell/training/README.md) used 800 games here.

Stockfish and human games are never used for learning.

~~~sh
g++ -std=c++17 -O3 -march=native -pthread binary/chess_practice.cpp -o chess_practice
mkdir -p runs/chess
./chess_practice practice runs/chess 900 24 2 1     # folder, seconds, threads, look-ahead, seed
./chess_practice match runs/chess/best.txt runs/chess/champion-1.txt 2 400 7 24
~~~

**Play it against Stockfish.** Get Stockfish from its own site, then run the following. The settings are `skill:0` to `skill:20`, `elo:1320` and up, or `full`. The last two numbers are the first opening and how many to play, each from both sides.

~~~sh
node binary/chess_stockfish.js ./chess_practice runs/chess/best.txt 4 path/to/stockfish elo:1500 0 8
~~~

It also counts how often Stockfish's reply was the one our player expected.

## The words

Each lesson is a set of facts and one sentence. For example, the facts might be `act=take, piece=knight, target=bishop, square=e5` and the sentence "My knight captures the bishop on e5." Nobody marks which word goes with which fact.

1. **Find names.** For each value of a fact, compare how often a word appears with it and without it. If each value has its own word, those words become one kind. That is how `e4` and `c6` both become a `<square>`, and what it learns around one square works for all 64.
2. **Learn the order.** For every pair of recent words or kinds, count what came next. Then ask which single fact best explains the differences, split on it and repeat.
3. **Keep track of what is left.** Some words show that an optional fact has been voiced. The number of facts still unspoken is one more thing it can ask about, so it knows when to stop.

Speaking follows the counts one word at a time. Two word memories can be merged by adding their lesson counts and learning again.

**What we supply.** The facts, taken from the player's own search or plan, and the example sentences in [lessons.py](lessons.py), which were written by Claude. The learner sees only facts and sentences. The commentary describes a decision already made. It does not change the move.

~~~sh
for i in 1 2 3 4 5; do ./chess_practice notes runs/chess/best.txt 3 40 ${i}000 > runs/chess$i.jsonl; done
python3 -m binary.doom.notes --iwad DOOM1.WAD --model MODEL --first SEED --games 120 --out runs/doom.jsonl
python3 binary/words_study.py --doom runs/doom.jsonl --chess runs/chess?.jsonl --player runs/chess/best.txt --out runs
~~~

The Doom recorder needs the [Hangar environment](doom/README.md) and a model from [experiment 144](doom/HANGAR144.md).

## Watch it

~~~sh
node binary/chess_watch.js ./chess_practice runs/chess/best.txt 4 path/to/stockfish 3 1 runs/game.json
python3 binary/chess_page.py --words runs/words.json --player runs/chess/best.txt --games runs/game.json --out watch-chess.html
~~~

Open the page and press **Play**. **Voice** reads the commentary aloud where the browser supports it. Sentences the teacher would not accept are marked as wording slips.
