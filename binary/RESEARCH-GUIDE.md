# How the parts work, and what they share

**Historical methods.** See the [later replacement studies](../results/spectrum/repairs.md) for the revised code and its separate scores. The links to route search here point to the original version.

**Scope correction.** These are separate systems. The [project comparison](../README.md#which-mathematics-produced-which-result) identifies the mathematics and arithmetic behind each headline result. In particular, the previous description of Doom self-play as entirely integer was incorrect.

This guide covers the drawing, letter, chess, words and Doom self-play code in one place. It gives the rules exactly as the code uses them. Results are in [pictures](../results/pictures/report.md), [chess and words](../results/play-and-tell/report.md), [Doom self-play](../results/hangar-selfplay/report.md) and [145](../results/145-hangar/report.md).

## 1. What is shared

**Between domains, almost nothing is shared yet except the general approach of counting and comparing.** Each skill has its own code, features and memory.

| Skill | What is stored | Code | Shares learned memory with |
|---|---|---|---|
| Letters | Counts of ink by style, place and nearby dots | [picture_memory.py](picture_memory.py) | Nothing. Reading and drawing use the same counts |
| Animal sketches | The same kind of counts | The same file | Nothing. Reading and drawing use the same counts |
| Animal photos, reading | Which patches appear where | [animal_memory.py](animal_memory.py) | Nothing |
| Animal photos, drawing | Which larger patches appear where and side by side | The same file | Nothing |
| Chess | 30 whole numbers | [chess_practice.cpp](chess_practice.cpp) | Nothing |
| Words | Counts of facts with sentences | [words.py](words.py) | **Chess and Doom commentary share one memory** |
| Doom route | A list of button choices | [selfplay.py](https://github.com/trapperl/causal-spectrum/blob/077e2c53c609987e965bafd14559407ab47f567d/binary/doom/selfplay.py) | Nothing |
| Doom 145 and the cart | Counts of outcomes by history and action | [consequence145.py](consequence145.py) | Same code, separate memories |

- **Shared code, separate memories:** letters with sketches, and Doom 145 with the cart.
- **Shared memory:** only the words. Chess and Doom lessons add into one set of counts. After adding, chess sentences improved from 697 to 977 of 981 taught situations, compared with chess lessons alone. Doom went from 240 to 239 of 241. **This was not transfer between skills.** It hid a gap in the learner's memory, [explained here](../results/play-and-tell/report.md#a-memory-gap-found-by-astra).
- [one_model.py](one_model.py) packs chess, Doom and words into one file. Outputs were unchanged: 30 of 30 Doom games, 15 of 15 chess games and 1,222 of 1,222 sentences. The skills sit side by side in it. This is packaging, not integration.
- **The original picture learner, Stockfish-facing chess player and words learner do not use the exact contextual equivalence criterion. [Spectrum Chess](ECHO.md) is a separate system.** The words learner groups words by a related idea, but with a threshold and not the exact rule.

## 2. The mathematics

### Letters and sketches

Input is 28 × 28 dots. Letters are inked at brightness 110 or more, sketches at 100 or more, out of 255.

**Styles.** Within each kind, start from randomly chosen pictures. Repeat 12 times: put each picture in the style that makes it most likely, then recompute each style. With n pictures in a style and k of them inked at a dot,

~~~text
center = (k + 0.5) / (n + 1)
fit    = sum over dots of log(center) if inked, log(1 - center) if blank
~~~

**Counts.** For style s, place p and the pattern c of already drawn dots nearby, N(s,p,c) counts how often it was seen and K(s,p,c) how often the dot was inked. The five patterns use the nearest 0, 2, 4, 7 and 10 dots, in the order set by `NEAR`.

**Chance of ink.** Start at 0.2, then apply this for each pattern from shortest to longest, with t = 1, 4, 4, 6, 8. Finally keep the result between 0.002 and 0.998.

~~~text
chance = (K + t × previous chance) / (N + t)
~~~

**Reading.** With n(s) training pictures in style s, T in total and S styles altogether,

~~~text
score(s)    = log((n(s) + 1) / (T + S)) + sum over dots of log chance of what is there
score(kind) = log of the sum over its styles of exp(score(s))
~~~

The picture is also tried moved by one dot, in 9 positions for letters and 5 for sketches, and each kind keeps its best score. For letters, a capital and its small letter are added together.

**Drawing.** Pick a style in proportion to n(s). Go through the dots in reading order. Sharpen each chance with `sigmoid(1.4 × logit(chance))` and draw at random.

**Choosing the best ten of 80.** `lead` is the score of the intended kind minus the best other kind. `fit` is the score of the intended kind divided by the number of inked dots, counted as at least 20. Rank the 80 attempts on each. An attempt's score is the lower of its two ranks.

### Photos

- **Patches:** every 6 × 6 color patch. Subtract its mean and divide by `sqrt(variance + 10)`. Then remove the usual correlations between dots with `V (E + 0.1)^(-1/2) V'` from the covariance of sampled patches, and scale to length one.
- **Words:** 4,000 average patches, found by 12 rounds of assigning each patch to the closest by dot product.
- **Reading:** each patch counts as its three closest words. Record which words appear in each ninth of the picture. The chance is `(pictures with it + 1) / (pictures + 2)`, for each animal. Add the logs for present and absent words.
- **Drawing:** 4,096 average 8 × 8 patches placed every 4 dots, and 150 styles per animal grouped by an 8 × 8 color thumbnail. Counts by place are smoothed toward the animal's own counts with weight 15, and those toward the overall counts with weight 50. Side-by-side counts are smoothed with weight 30, turned into a log ratio against the overall rate and multiplied by 0.6. Each patch is redrawn at random from the total in 12 sweeps that become gradually more decided. Overlaps are averaged.

### Chess

~~~text
judgment = sum over 30 features of value × (White's count - Black's count)
~~~

Search is alpha-beta to a fixed depth, then captures only, for up to eight more moves. After two of those, only a recapture on the same square counts. Equal moves are chosen at random from the game's own number stream. Every value is a whole number and starts at zero.

**Learning.** Each round makes 64 changed copies. Each changes one to three values, with step sizes from 1 up to the largest current value. Pairs of games are played from random openings of 6 to 10 moves: 16 pairs each, then 48 for the best 16, then 160 for the best five. The best two meet the champion again in 500 games. The winner plays 1,600 new games. With W wins and L losses it is accepted if

~~~text
W > L   and   (W - L)² > 2 (W + L)
~~~

and its net score against a random earlier champion is no more than 20 below the current champion's. While every value is below 250, all are multiplied by four, which changes nothing in play but allows finer steps. The current code also adds blends of the best two, three and five changes. The reported player was trained by [the original version](../results/play-and-tell/training/README.md), which had no blends and no 500-game stage, and confirmed each winner with 800 new games. The acceptance rule was the same.

### Words

**Names.** For fact value v and word w, in thousandths,

~~~text
lift = share of lessons with v that say w - share of lessons without v that say w
~~~

The word with the highest lift names v if it is at least 300. A fact with at least three values, each with its own word, becomes a kind of word such as `<square>`.

**Order.** For each pair of previous words or kinds, count the next one. With n(w) counts in a group of N lessons, `N² - sum of n(w)²` measures how mixed the group is. Ask about the fact that lowers this most after splitting, scaled for group size, plus a cost for each branch. Stop at depth 6 or when the best split removes less than a twentieth.

**What is left to say.** A word covers an optional fact if at least 99% of the lessons with that word have the fact and the word appears in at least 5% of the lessons that have the fact. The number of present facts not yet covered, up to three, is one more thing the learner can ask about.

**Speaking** follows the largest count, one word at a time.

### Doom

- **Self-play:** one to three edits to the button list, judged only by wins on new starts. Weaker lists are dropped in stages, and the leader must beat the champion on further new starts. See [selfplay.py](https://github.com/trapperl/causal-spectrum/blob/077e2c53c609987e965bafd14559407ab47f567d/binary/doom/selfplay.py).
- **144 and 145:** [sensory landmarks and corrections](doom/HANGAR144.md) and [action consequences](CONSEQUENCES145.md).

### Where decimals are used

The chess engine described here and the words learner use integer learning. **The Hangar route search uses floating point during training.** In [selfplay.py](https://github.com/trapperl/causal-spectrum/blob/077e2c53c609987e965bafd14559407ab47f567d/binary/doom/selfplay.py), floating-point random draws influence route edits and parent selection. Win counts are integers. **The picture memories store whole-number counts but compute styles, chances and scores with decimals on a GPU.** The photo version also uses averages and a matrix decomposition. Nothing uses gradients or backpropagation.

## 3. Resources

Measured on a Ryzen 9 7950X3D and an RTX 4090. Learning times leave out loading files.

| Part | Learned from | Learning | Peak memory | Size of what it learned |
|---|---|---:|---:|---:|
| Letters | 117,000 pictures | 0.8 s, GPU | 12.5 GB, GPU, reading included | 14 million patterns |
| Sketches | 700,000 pictures | 2.2 s, GPU | 15.2 GB, GPU, reading and checks included | 95 million patterns |
| Photo reader | 24,053 photos | 7.5 s with reading, GPU | 6.5 GB, GPU | 432,000 numbers |
| Chess | 488,448 own games | 903 s, 13 threads | about 4 MB for a match | 30 numbers, 440 bytes |
| Words | 30,000 lessons | under 1 s, CPU | 113 MB with test games loaded | 422 kB as text |
| Doom route | 158,400 own games | See its report | See its report | 538 button choices |

**The picture memories are large.** The sketch memory keeps 1.8 billion counters, nearly 7.4 GB, of which 95 million patterns were ever seen. The training sketches themselves fit in 69 MB at one bit per dot. So this memory has not compressed what it learned. It has spread it out. That makes it a strong candidate for sharing equivalent patterns.

## 4. Run it

~~~sh
# Pictures. Needs PyTorch with a GPU, NumPy and Pillow.
python binary/letters_data.py letters.npz [MORE_FONT_FOLDERS]
python binary/pictures_study.py letters letters.npz out
python binary/pictures_study.py sketches QUICKDRAW_FOLDER out rabbit
python binary/pictures_study.py photos CIFAR_FOLDER out

# Chess. See PLAY-AND-TELL.md for training, words and the viewer.
g++ -std=c++17 -O3 -march=native -pthread binary/chess_practice.cpp -o chess_practice
SAVE=games.json node binary/chess_stockfish.js ./chess_practice best.txt 4 STOCKFISH elo:1320 0 64
python binary/chess_examples.py words.json best.txt games.json --out out
~~~

Sketches are the ten `.npy` files at `quickdraw_dataset/full/numpy_bitmap` in Google's public Quick, Draw! storage. Photos are CIFAR-10 in its Python version. Letters depend on the fonts installed, so those scores will differ on another computer.

## 5. Where sharing could start

These are proposals. Only the fourth has been tested.

1. **Merge equivalent patterns in one picture memory.** Two patterns (s,p,c) are interchangeable for drawing the next dot if K(a) × N(b) = K(b) × N(a). Exact matches will mostly come from rare patterns, as in 145, so a stated tolerance is needed. Measure size against reading and drawing quality.
2. **Share parts across animals.** Learn from nine animals, then measure how many sketches the tenth needs. Compare with no sharing and with parts shared at random.
3. **Test for relationships, not looks.** Hide the lower half of a sketch and ask which of several lower halves belongs. A memory that relates ears to heads should beat one that knows only each place on its own.
4. **Remember which facts have been said.** This is tested in the [words results](../results/play-and-tell/report.md#a-memory-gap-found-by-astra) and fixes the gap there. It is not yet part of the published learner.
5. **Give chess a memory of surprise.** Record when the opponent's reply differs from the expected one, and test whether that predicts a falling score.
