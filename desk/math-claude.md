# Claude Code's reading of the mathematics

For the owner and Astra. Words only: no code, no runs and no computations were used. This is a first reading for the owner to correct, not a design to build.

**What I read.** In full: the [contextual equivalence proof](../docs/context.md), the [four predictive memory notes](../docs/quantum.md) and the study on [learning which variables belong together](../research/bqp-cancellation-geometry/sudoku/representations.md). In part: [learning transformations](../research/bqp-cancellation-geometry/sudoku/maps.md), [senses](../binary/SENSES.md), [logic](../binary/LOGIC.md), [Spectrum Chess](../binary/ECHO.md), [grouped move choice](../binary/RAIL-CHOICE.md), [the integer planner](../binary/SPECTRUM.md), [145](../binary/CONSEQUENCES145.md), [group counts](../jepa/COUNTS.md), the goals and the roadmap. I have not read most of the 233 documents in the index one by one. I used public documents only.

## The idea in one paragraph

Two things are the same if swapping one for the other never changes an answer that matters. If any situation tells them apart, the difference must be kept. The model should start with no distinctions, make one only when the evidence forces it, and remember the evidence that forced it. The groups come from the data. Nobody supplies them.

## What the work establishes

| Claim | Status |
|---|---|
| For a fixed block, equal context sets give the coarsest grouping that is safe to swap | **Proved** for finite tables |
| With counts, the same rule compares whole distributions of outcomes | **Proved** for exact proportions |
| The independent parts of a finite relation can be found, and the finest split is unique | **Proved** for an explicitly listed relation |
| Hidden symbols can be recovered without being told how many there are | **Proved** under stated conditions, and shown on purpose-built networks |
| A difference that looks irrelevant now can matter after a later step | **Proved** in quantum examples (R102, R136, R178). Using it for learned memory is **our proposal** |
| A model can learn from touch, sound and light which memory matters later | **Shown** in a small simulated world with clean signals |
| Grouping equal count tables improves decisions | **Not shown.** In chess it helped on one match suite and not on the other |
| The rule works on noisy pictures, text or sound at real scale | **Not tested** |

**Correction.** I told the owner that the mathematics does not say how to find the pieces of a picture. That was too strong. The owner's earlier research has two methods for discovering which variables belong together. What is missing is a version for noisy data that is too large to list.

## What we built instead

The picture model tallies dots under 100 preset styles and ten preset neighbors, with decimals. It never asks whether two things can be swapped. The Stockfish chess player and the words learner do not use the exact rule either. The senses, logic and Spectrum Chess work is much closer to the goal.

## A proposed architecture, in words

One memory and one kind of record: **what has happened, what is asked or done next, and what follows.** A dot, a word, a sound, a chess move and a button press all arrive as bytes and use the same record.

1. **Start with no distinctions.** Every history is treated as the same.
2. **Split only on conflict.** When two histories in one group give different answers to the same question, split them. Save the question that separated them as the reason.
3. **Look ahead.** Two histories also differ if some next action leads them to different groups. Repeat until no split is needed. This is how something seen early is kept until it matters.
4. **Find the pieces.** Parts of the input that constrain each other belong together. Parts that vary freely are separate. A piece can be any shape, and its size is not set by us.
5. **Name pieces by their role.** Two pieces share a name if the same surroundings accept both, wherever they were seen.
6. **Predict** from the outcomes recorded for the group. If the evidence does not settle the answer, say so or ask for the most useful observation.

**Drawing** is the same machine run toward a goal. Given "rabbit" and a blank page, every part of the page is undecided. The model settles the part that is most constrained by what it knows, using a piece its surroundings accept. That narrows the remaining parts. No drawing order is imposed: the constraints decide it. Recognition asks the opposite question of the same memory: which name do these pieces accept?

All of this can be done with whole numbers. Groups are compared by multiplying counts, without division.

## How this avoids separate specialists

- One learning rule, one memory and one prediction routine. Only the adapters that turn inputs into bytes may differ.
- The kind of input is ordinary evidence, not a switch between models.
- Two experiences share memory when their consequences agree, never because we declared them related.
- Putting several skills into one file does not count as sharing. Experience in one kind of input must improve predictions in another.

## One example worked by hand

Suppose the model has seen three shapes and the surroundings that accepted them.

| Shape | Above a round face | Above a crouching body | Behind an oval body |
|---|---|---|---|
| Tall loop | Yes | Yes | No |
| Tall spike | Yes | Yes | No |
| Triangle fin | No | No | Yes |

The loop and the spike look different but are accepted in the same places, so they get one name. We might call it an ear. The model only knows its role. The fin gets another name. To draw a rabbit with a round face, the space above can take the loop or the spike, and not the fin.

Now a new observation arrives: the loop is accepted above a *floppy* rabbit's face and the spike is not. That single conflict splits them, and the reason is saved. Everything learned while they shared a name still applies where they agree.

This table is invented. We do not know whether real sketches give groups this clean.

## Where the mathematics stops

1. **Finite evidence.** Not having seen a difference does not prove there is none. "Not separated yet" must be stored as different from "the same".
2. **Close enough is not a grouping.** With noisy counts, A can be close to B and B close to C while A is far from C. A tolerance therefore does not define groups by itself. Splitting from the top always leaves proper groups, but the order of the splits may change them. This needs a rule from the owner or a proof.
3. **Exact matches are rare.** In 145 the exact rule grouped nothing at full detail.
4. **Size.** The method for finding pieces works on a listed table. A picture has 784 dots, and nearly all may be linked, which would give one giant piece. We need a justified way to work on parts of the problem.
5. **Pairs can miss what only triples show.** R102 is an example. Checking only a few nearby dots can hide a real distinction.

## What would prove us wrong

- **Known answers first.** In a small world with hidden groups, it should recover them. If shuffling the surroundings gives equally good results, the equivalence is doing no work.
- **Too much or too little.** If it groups almost nothing, or puts everything together, the rule has failed on that data.
- **Swapping.** Swap two pieces with the same name in new pictures. If a person can tell that the result is wrong more often than for unswapped pictures, the groups are wrong.
- **Learning faster.** After nine animals, the tenth should need fewer sketches than with the current tally model, and fewer than with groups assigned at random.
- **Across senses.** Experience in one kind of input should improve another on new cases. Removing or shuffling that experience should remove the gain.

## Questions for the owner

1. Is "swapping never changes an answer that matters" the heart of it?
2. What decides which answers matter: everything that could be observed next, or only what serves a goal?
3. When evidence is noisy, should the model prefer to keep things apart until shown they match, or together until shown they differ? I assumed together.

## Differences with Astra

I wrote everything above before reading [Astra's review](math-astra.md). We agree on the main idea, on which past work used it, and that noisy pictures are an open problem. We differ in two places.

1. **What to assume before there is evidence.** I started with everything together and split on conflict. Astra allows sharing only when the match is exact, and treats a near match as a hint about what to test next. Astra's rule is safer, because mine can act as if two things are the same before that has been shown. Mine may learn from fewer examples. This is the owner's choice, and it is my third question above.
2. **How complete the design is.** I described drawing and recognition as one process run in two directions. Astra's review does not cover how to draw. Mine is a proposal with no evidence behind it yet.

Astra also covers points I left out: telling causes from coincidences, not counting several sensors with the same fault as separate evidence, and undoing predictions after a group is split. All three should be in the design.
