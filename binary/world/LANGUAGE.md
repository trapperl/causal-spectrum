# Learning to answer questions from new facts

[Reader](language.h) · [Span evidence](reader.h) · [Teacher demonstrations](lessons/) · [Results](lessons/scores.txt) · [Scorer](evaluate_language.cpp)

The new capability is **grounded question answering**. A teacher supplies examples. The student learns which relations to follow, which values to substitute and, in some cases, how to assemble a sentence. At inference it needs only the checkpoint and the supplied facts or recent stream. It can abstain. It can also be confidently wrong.

## Try it

~~~sh
make -C binary/world
W=runs/world/world
M=Stream-Language.csw
$W language "$M"
$W ask "$M" "Vero owns a violin. The violin is green." "Explain the color of the instrument Vero owns."
$W ask "$M" "Vero owns a violin. The violin is silver." "Explain the color of the instrument Vero owns."
$W ask "$M" "Tali has a drum. The drum is gold. The violin is pink." "What color is the item Tali has?"
$W live "$M"
~~~

For the last command try these input lines. The hex encodes `Jo owns a horn. The horn is blue.`

~~~text
reset
learn 4a6f206f776e73206120686f726e2e2054686520686f726e20697320626c75652e
ask "-" "Describe what Jo owns."
quit
~~~

The first field of a reply is the answer. The rest shows its learned path or a span margin and a score. Scores are ranking values. They are not probabilities, and a path is an explanation of the computation rather than a proof of truth.

## What generalized

The release file `Stream-Language.csw` is 109,553,029 bytes. It continues [Stream-Roles](TRANSFER.md) with 367 demonstrations, bringing the byte count to 1,605,110. The path search found candidate programs for 195 of the 334 positive examples. This count describes alignment, not correctness. The question table has 183 forms and 111 distinct normalized program rows. There were 33 negative demonstrations.

**The model generalizes under substitutions within a restricted grammar. It fails as a general English reader.** Both results matter.

| Evaluation | Exact student | Nearest demonstration |
|---|---:|---:|
| New names and objects | 200 / 200 | See aggregate |
| New two-link combinations | 200 / 200 | See aggregate |
| Invented regular verbs | 200 / 200 | See aggregate |
| All controlled examples | 600 / 600 | 14 / 600 |
| Natural questions used for development | 7 / 24 | 1 / 24 |
| Fresh independently written natural questions | 7 / 30 | 0 / 30 |

The [generator](language_challenge.py) creates 100 pairs in each controlled family. The members of a pair differ in one fact token, the question stays the same and the correct answer changes. Both members were correct in 300 of 300 pairs. Generated names are shared between the two members and unique across pairs. The vocabulary and answer roles change. The underlying patterns are simple and deliberately exercise the reader's English assumptions. These are not 600 independent tests of language comprehension. Nearest-example retrieval uses multiset Jaccard similarity over the evidence and question. It cannot construct a novel answer, so it is a weak baseline here.

The first [independently authored test](lessons/blind.tsv) scored 9/24 on an earlier 223-example build, with only 3/18 correct answers and six correct abstentions. Its failures motivated adding span evidence and 144 new teaching examples. On reevaluation it scored 4/18 positive and 3/6 negative. The changes increased false answers. The [second set](lessons/blind2.tsv) came from a separate authoring pass and was kept out of development. On this set the shipped checkpoint answered 3/24 positive examples exactly, abstained on 11 of the 24 and returned an incorrect or incomplete answer on ten. It correctly abstained on four of six unanswerable questions. Of the eight paraphrases and six two-fact questions in this set, zero were exact. Neither evaluation is an external benchmark.

All prompts and answers were authored or generated in this project. No exact evidence-and-question pair in the test sets matched a training pair. Matching ignores case and punctuation but requires all words including articles. For example, `canoe` was scored wrong for `a canoe`. A prediction like `stew` for `flatbread` is a substantive error. [Raw outputs](lessons/scores.txt) show both. There is no claim that the underlying free-running byte generator is now fluent or that the language extension preserves all other task performance after further training.

## Reproduce

Use the V5 file whose SHA-256 is recorded in [the output](lessons/scores.txt). To regenerate V5, use [its instructions](TRANSFER.md) at commit `2801d6a70993f1061556705c34d8dd07ed99720e`. Then use the current checkout for these commands. No teacher process is required.

~~~sh
set -eu
D="$PWD/runs/language-replay"
mkdir -p "$D"
make -C binary/world OUT="$D" "$D/world" "$D/evaluate_language" "$D/test_language"
"$D/test_language"
cat binary/world/lessons/teacher-?.tsv > "$D/expanded.tsv"
python3 binary/world/language_challenge.py "$D/pairs.tsv"
m="$D/Stream-Language.csw"
"$D/world" teach Stream-Roles.csw "$m" "$D/expanded.tsv"
"$D/evaluate_language" "$m" binary/world/lessons/blind2.tsv "$D/expanded.tsv"
"$D/evaluate_language" "$m" binary/world/lessons/blind.tsv "$D/expanded.tsv"
"$D/evaluate_language" "$m" "$D/pairs.tsv" "$D/expanded.tsv"
sha256sum "$m" "$D/expanded.tsv" "$D/pairs.tsv"
~~~

The final argument to `evaluate_language` only supplies examples to the retrieval baseline. Omit it for teacher-free evaluation. The individual `ask` and `live` calls never load a lesson file. `teach` also accepts a pipe with `-` in the last position, or `-` in the input checkpoint position for a fresh model. In a live session, `teach "passage" "question" "answer"` adds one lesson and `save FILE` commits it. The raw training path alone has no supervision for identifying the fields of a lesson.

## How the teacher and student work

The teachers were Codex assistants authoring examples for this project. No external model weights, private conversations, logits, GPU or paid inference service were used. This is output-only teaching. The data can also come from an offline teacher using the same four-column TSV interface. Its answer is one line, typically a short span, a sentence or `UNKNOWN`. The student learns without gradients using integer counts and comparisons.

One `teach` operation routes each demonstration into two parts of the same checkpoint.

1. The actual evidence, question and answer, with line breaks and Q/A markers, continue the continuous byte learner. Example IDs are excluded. Earlier byte forecasts can change as with any continuation. The supplied V5 checkpoint remains separate.
2. An explicit English front end observes the three fields. It uses token boundaries, a small set of function words, inflection heuristics, simple subject and predicate positions, and limited pronoun reuse. It proposes directed relation links and their inverses. A question can read a separate passage or the most recent 256 bytes of ordinary stream history. This reader uses its own evidence tables. It cannot infer the meaning of arbitrary binary sensor encodings.

The learner aligns a phrase from the question with a graph node. Search follows up to three links, without revisiting a node. When a path ends at the teacher's answer, replace the source entity in the question with `@` and record the path. An inverse link has a minus sign. A predicate appearing in both the question and the path can become a shared variable `$`. One observed example can support several plausible paths. Unsupported examples still update the byte learner.

Consider a teacher who asks for the color of the object someone carries. A possible induced program is

~~~text
what color be item @ $  ->  $ be
~~~

This applies the predicate supplied by the question to the bound subject and then reads a property of the resulting object. A new subject, relation and object can all be absent from the original demonstration. For a sentence answer, the learner can also align the source, intermediate entities and destination with spans in the teacher's response. It retains constants and references like `^0 owns the ^2 ^1.`. These slots can produce a new answer. A quoted clause can also be returned. The system does not learn arbitrary grammar from scratch.

For the [weighted contextual rule](../../docs/context.md), let $C(q,p)$ count demonstrations linking a question form $q$ to a program $p$. Proportional nonempty rows give the same normalized program answers. `language` counts these signatures by GCD reduction. The program score includes $\lfloor 80 C(q,p)/\sum_s C(q,s)\rfloor$ alongside ordered token overlap and a bonus for a shared predicate binding. The exact comparison concerns that conditional term only. Surface similarity, question-specific binding, missing facts and recency can still change a final answer. The highest-scoring supported path wins, with a later final fact favored on ties. Explicit negative demonstrations can veto a weak approximate match.

When the best route scores below 900, a second read can select a one-to-four-word span. Teacher spans are positive rows and competing intervals are negative rows. Shared contexts include adjacent words, word shapes, boundaries, overlap with the question and the same features paired with its opening question word or phrase. This read adds clipped integer log enrichment scores. With $p$ positive spans among $n$, let $k=\lfloor n/p\rfloor$. A column with $a$ positives in $b$ spans contributes $\log_2((a+1)k/(b+k))$ clipped to four bits in either direction. The counts overlap. This is a ranking heuristic. It needs lexical overlap and a minimum score and lead over a different phrase. A low margin leaves the original route or abstention in place.

Limits include a 1,024-token passage, 96-token question, 4,096 candidate paths and three links. Punctuation, case and morphology assume simple English. Neither the relation reader nor the span read is general dialogue. The model has no external teacher at inference. The entire checkpoint should be treated as containing recoverable training data.
