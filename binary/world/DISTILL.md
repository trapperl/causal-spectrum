# A reader trained on new articles

[Measurements](distill/qamr-results.json) · [Student](distilled.h) · [Learned questions](partition.h) · [Frozen teacher](distill/teacher.py) · [4090 protocol](../../desk/165.md)

**The first real reading result comes from human annotations.** The student learns to locate an answer in a supplied passage. The 8B teacher is a separate job. The shared-context feature lost its first comparison, so the released reader leaves it out. The earlier byte model and its existing mathematics remain in the checkpoint.

## What the user gets

Open `Stream-Reader.csw` with the current build. `ask` uses the earlier reader's trained relation routes when they reach its existing threshold of 900. Otherwise it asks the new student. `extract` asks only the new student. `ask6` preserves the old reader, including its old span fallback. In `live`, `ask "-" "question"` reads up to the latest 256 stream bytes. A supplied passage can be longer. Offsets in student explanations are zero-based, end-exclusive byte offsets.

~~~sh
make -C binary/world
W=runs/world/world
M=Stream-Reader.csw
"$W" language "$M"
"$W" ask "$M" "Mesra owns a horn. The horn is green." "What color is the item Mesra owns?"
"$W" extract "$M" "The climbers reached Warsaw by train." "Where did the climbers arrive?"
"$W" live "$M"
~~~

In the example above the combined reader gets the horn color right. The new extractor returns “reached Warsaw by train” for the city, illustrating an incorrect answer boundary.

The released file is 117,657,401 bytes. The student adds 8,104,372 bytes. I verified that `world undistill` restored the entire 109,553,029-byte V6 file byte for byte. Predictions, drawings and other capabilities of the underlying system get no new supervision from this fit. V7 adds a read to one world checkpoint. The reader alone cannot generate free text or improve the unconditional byte law. Live `teach` still updates V6 and the stream. Refitting a frozen student takes a V6 checkpoint and a batch of examples.

## What transferred

The source is the [QAMR readable training file](https://github.com/uwnlp/qamr/tree/956b0eb2d5857f4aafa1af257ba06fa6cb683b99/data/readable) from [Michael et al.](https://aclanthology.org/N18-2089/). I used an internal article split of its training partition. This is a development result. It is not an official QAMR score. The data preparation and scorer are [here](distill/qamr.py) and [here](distill/score.py). A fresh split must be used for confirmation after using this result to select a configuration.

I withheld 142 of 713 articles by seeded hash before fitting, removed overlapping normalized sentences and grouped duplicate questions. Of 38,263 training rows, 690 answers could not align to whole words. Those rows contributed unlabeled text statistics only. The student learned from 37,573 tagged questions. There were 9,761 held-out questions and 3,646 had multiple references. The metric uses best-reference SQuAD normalization, ignoring case, ASCII punctuation and English articles.

| Policy on the same held-out questions | Exact | Exact rate | Token F1 |
|---|---:|---:|---:|
| Previous V6 | 764 | 7.83% | 11.87% |
| One word near matching question words | 1,774 | 18.17% | 22.85% |
| Learned extractor with the shared-context walk | 3,649 | 37.38% | 46.26% |
| Same fit with the three walk inputs held constant | 3,747 | 38.39% | 47.00% |
| Released `ask` with earlier routes protected | 3,734 | 38.25% | 47.03% |

The difference from switching the walk on was **−1.00 percentage point** exact. A paired bootstrap over articles gave a 95% interval of −1.63 to −0.44 points. A different fit can produce different tree splits even in columns that never directly use the walk. This comparison measures this use of the operator. The much larger gain over V6 mixes changes in both architecture and data volume.

The [transfer audit](distill/audit.py) excludes questions whose normalized wording appeared in either QA training source, and questions with **any** accepted normalized answer among the training labels. On the remaining 5,296 cases, `ask` got 1,495 exact (28.23%), V6 got 336 (6.34%) and the proximity rule got 529 (9.99%). The answer can still be copied from the new sentence. This check does not establish that the words were absent from previous byte streams, or that the model can answer from memory.

The old relation rule took precedence on 282 of the 9,761 cases, costing 13 net matches. The combined model retained 600/600 exact on the old [controlled pairs](language_challenge.py). On the previously examined [30 natural examples](lessons/blind2.tsv) it fell from 7 to 4. It got 4/24 positive questions and failed to abstain on all six negatives. **Every QAMR example was answerable.** The release has no trained rejection gate and often guesses. Longer prose, unsupported questions and compositional language remain open problems.

## What is learned

The student runs entirely on integers and uses no gradients. It splits text at whitespace, strips outer ASCII punctuation for comparisons and keeps the original byte offsets. It builds frequency ranks from the training corpus. Case, digits, sentence breaks, length, local and sentence-wide overlap, neighboring words and frequency ranks supply observations. The code has 52 feature positions, a 32-word maximum span and no hand-written list of English predicates, prepositions, nouns or question words in the new extractor. These design choices and the five boundary classes are supplied. The learner discovers the conditions and combinations that predict each class. This is partial representation learning.

**Using the owner's operator.** Give every spelling $w$ one column for the left neighbor rank and another for the right on each occurrence. The 63 most frequent words get their own ranks. Other neighbors and missing neighbors share rank zero. This produces a count matrix $M$. Divide each nonempty row by its integer gcd and intern identical reduced rows, keeping every original multiplier. This is an exact compression for the following empirical read, with no claim about interchangeability in other tasks.

Let $F_q(w)$ indicate membership in the current question. The feature before bucketing is

$$
a_c=\left\lfloor 2^{24}\frac{\sum_w M_{wc}F_q(w)}{\sum_w M_{wc}}\right\rfloor,\qquad
b_w=\left\lfloor\frac{\sum_c M_{wc}a_c}{\sum_cM_{wc}}\right\rfloor.
$$

Empty columns contribute zero. Each grouped row has the same $b_w$ because its multiplier cancels in the second pass. The first pass retains the original multiplicities. Relative to the real-valued walk, the two floors lose less than two units on the $2^{24}$ scale. The student can ask about the bit lengths of $b_w$ at three neighboring positions. Holding those fields constant at fit time prevents any tree from splitting on them. Their values at inference then have no influence. This is the `distill-flat` control.

**Learning the questions.** Mark exact whole-word occurrences of each demonstrated answer as single, begin, interior and end. Everything else is outside. Keep all marked positions and a seeded one in eight sample of outside positions. A tree node contains an empirical five-outcome law. For each candidate partition, maximize the sum over its children $u$ of

$$
\left\lfloor 65536\,\frac{\sum_y n_{uy}^2}{\sum_y n_{uy}}\right\rfloor .
$$

This is the count-weighted reduction in Gini impurity up to a fixed parent term and rounding. It is a standard decision-tree criterion. Search cuts in 12 sampled fields per node, then repeat inside the winning groups. A later question can depend on earlier answers. This greedy search can miss a distinction that needs several fields at once. The ensemble has 24 trees, at most 120,000 examples per tree and depth at most 16. The decoder combines endpoint and interior votes and copies the highest-scoring contiguous byte range. The votes are rankings, not calibrated probabilities.

With at least 256 usable lessons and 12 negatives, reserve roughly one in five passages by hash for learning when to abstain. The separate decision uses question coverage, boundary agreement and the margin over the runner-up. Fitting it requires both answerable and unanswerable examples. Only unlabeled vocabulary statistics use all training passages. Errors and out-of-budget teacher requests are marked `!` and excluded from supervision. The explicit negative label is `-`.

**Teacher transfer.** The frozen teacher can supply exact quoted answers and 256 bits per training word type. The teacher averages input embeddings across subwords, samples 256 evenly spaced coordinates and thresholds each by its training-vocabulary median. The student reads Hamming agreement with question words, including alternate words at nearby positions. The codes are static type representations. No hidden-state imitation, teacher probabilities or teacher process at inference. The optional teacher uses floating point. The exported interface and student use integers only.

## Replay the local fit

Use the [V6 checkpoint](LANGUAGE.md) with digest in [the record](distill/qamr-results.json). The raw source is public and is fetched only by the explicit curl command. The preparation script verifies its SHA-256. Keep the raw files and the generated attribution manifest under `runs/`.

~~~sh
set -eu
D="$PWD/runs/qamr"
T=binary/world/distill
mkdir -p "$D"
make -C binary/world OUT="$D" "$D/world" "$D/check_distill" "$D/evaluate_distill" "$D/evaluate_language"
curl -fL https://raw.githubusercontent.com/uwnlp/qamr/956b0eb2d5857f4aafa1af257ba06fa6cb683b99/data/readable/train.tsv -o "$D/raw.tsv"
python3 "$T/qamr.py" --train "$D/raw.tsv" --out "$D"
"$D/world" distill Stream-Language.csw "$D/walk.csw" "$D/fit.tsv" -
"$D/evaluate_distill" --single "$D/walk.csw" "$D/localtest.tsv" > "$D/first.tsv"
"$D/check_distill" "$D/fit.tsv" "$D/localtest.tsv" "$D/first.tsv" > "$D/controlled.tsv"
python3 "$T/score.py" --answerable-only --walk-control --gold "$D/localtest.json" --pred "$D/controlled.tsv" --out "$D/metrics.json"
M="$D/Stream-Reader.csw"
"$D/world" distill-flat Stream-Language.csw "$M" "$D/fit.tsv" -
"$D/world" undistill "$M" "$D/recovered.csw"
cmp Stream-Language.csw "$D/recovered.csw"
python3 "$T/audit.py" --data "$D" --world "$D/world" --model "$M"
python3 binary/world/language_challenge.py "$D/pairs.tsv"
"$D/evaluate_language" "$M" "$D/pairs.tsv" | tail -1
"$D/evaluate_language" "$M" binary/world/lessons/blind2.tsv | tail -1
~~~

`student` in the local scorer names the walk candidate and `no_walk` names the selected extractor. The audit separately measures the released routing policy. The [Qwen job](../../desk/165.md) is independent and starts from the same earlier QA lessons, with none of these QAMR annotations.
